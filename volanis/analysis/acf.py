import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch
from tqdm import tqdm

from ..volume import Tile, Volume
from .sampling import grid_tiles, inside_image, keep_tiles, tile_tissue, tissue_masks
from .sums import covariances, masked_sections, masked_strips, pair_counts, xy_sums, z_sums


SEED = 0  # seed for random numbers
DIRECTIONS = ("xy", "x", "y", "z")
SWITCH_PIXELS = 8  # a coarser level takes over from this many of its own pixels
OVERVIEW_PIXELS = 2048  # largest side of the saved overview image


@dataclass(frozen=True)
class Profile:
    """A curve by distance, and each tile's curve (None once joined)."""

    lags_um: np.ndarray
    measured_curve: np.ndarray
    spacing_um: float
    tiles_curves: np.ndarray | None


@dataclass(frozen=True)
class AutocorrelationResult:
    """Joined curves per direction and channel, each level's curves and tiles as (x, y, width, height) rows, the share
    of sections with tissue at the mask's level, and an overview image at meta["overview_level"]."""

    xy: dict[int, Profile]
    x: dict[int, Profile]
    y: dict[int, Profile]
    z: dict[int, Profile]
    levels: dict[int, dict[str, dict[int, Profile]]]
    tiles: dict[int, np.ndarray]
    coverage: np.ndarray
    overview: np.ndarray
    meta: dict

    @property
    def channels(self):
        return sorted(self.xy)

    @classmethod
    def from_levels(cls, levels: dict[int, dict[str, dict[int, Profile]]], tiles: dict[int, np.ndarray], coverage: np.ndarray, overview: np.ndarray, meta: dict) -> "AutocorrelationResult":
        joined = _join_levels(levels)
        return cls(xy=joined["xy"], x=joined["x"], y=joined["y"], z=joined["z"], levels=levels, tiles=tiles, coverage=coverage, overview=overview, meta=meta)

    def save(self, path):
        # Only the levels are saved: the joined curves are rebuilt from them on load.
        arrays = {"meta": np.array(json.dumps(self.meta)), "coverage": self.coverage, "overview": self.overview}
        for level, level_profiles in self.levels.items():
            arrays[f"l{level}_tiles"] = self.tiles[level]
            for direction in DIRECTIONS:
                for channel, profile in level_profiles[direction].items():
                    arrays[f"l{level}_{direction}_curve_c{channel}"] = profile.measured_curve
                    arrays[f"l{level}_{direction}_tiles_c{channel}"] = profile.tiles_curves
        np.savez(path, **arrays)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            finest = meta["levels"][0]
            levels = {}
            tiles = {}
            for level in meta["levels"]:
                levels[level] = {}
                tiles[level] = data[f"l{level}_tiles"]
                for direction in DIRECTIONS:
                    if direction == "z":
                        spacing = meta["z_spacing_um"]
                    else:
                        spacing = meta["xy_spacing_um"] * 2 ** (level - finest)
                    levels[level][direction] = {}
                    for channel in meta["channels"]:
                        curve = data[f"l{level}_{direction}_curve_c{channel}"]
                        lags = np.arange(len(curve)) * spacing
                        levels[level][direction][channel] = Profile(lags, curve, spacing, data[f"l{level}_{direction}_tiles_c{channel}"])
            coverage = data["coverage"]
            overview = data["overview"]
        return cls.from_levels(levels, tiles, coverage, overview, meta)


def level_ranges(spacings_um: dict[int, float]) -> dict[int, tuple[float, float]]:
    """Distances [start, stop) each level is in charge of, from its pixel size: up to SWITCH_PIXELS pixels of the next
    level."""
    sorted_levels = sorted(spacings_um)
    ranges = {}
    start = 0.0
    for index, level in enumerate(sorted_levels):
        stop = np.inf
        if index + 1 < len(sorted_levels):
            stop = SWITCH_PIXELS * spacings_um[sorted_levels[index + 1]]
        ranges[level] = (start, stop)
        start = stop
    return ranges


def _join_levels(levels: dict[int, dict[str, dict[int, Profile]]]) -> dict[str, dict[int, Profile]]:
    """One curve per direction: X and Y from the level in charge of each distance, Z from the finest level."""
    finest = levels[min(levels)]
    joined = {"z": finest["z"]}
    for direction in ("xy", "x", "y"):
        joined[direction] = {}
        for channel, finest_profile in finest[direction].items():
            spacings = {level: levels[level][direction][channel].spacing_um for level in levels}
            lag_parts = []
            curve_parts = []
            for level, (start, stop) in level_ranges(spacings).items():
                profile = levels[level][direction][channel]
                used = (profile.lags_um >= start) & (profile.lags_um < stop)
                lag_parts.append(profile.lags_um[used])
                curve_parts.append(profile.measured_curve[used])
            joined[direction][channel] = Profile(np.concatenate(lag_parts), np.concatenate(curve_parts), finest_profile.spacing_um, None)
    return joined


def _section_means(volume: Volume, channels: list[int], masks: np.ndarray) -> np.ndarray:
    """Mean of each channel in each section's tissue, as (channel, section)."""
    depth = len(volume)
    means = np.zeros((len(channels), depth))
    for section in range(depth):
        tissue = masks[section]
        if tissue.any():
            image = volume.read_slice(section)[..., channels]
            means[:, section] = image[tissue].mean(axis=0)
    return means


def _overview(volume: Volume, channel: int) -> tuple[np.ndarray, int]:
    """The channel summed over the sections as uint8, at the first level with at most OVERVIEW_PIXELS per side, and
    that level."""
    overview_volume = volume
    while max(overview_volume.shape[1:3]) > OVERVIEW_PIXELS:
        overview_volume = volume.at_level(overview_volume.level + 1)
    _, height, width, _ = overview_volume.shape
    total = np.zeros((height, width))
    for section in range(len(overview_volume)):
        total += overview_volume.read_region(section, 0, 0, width, height, channel=channel)[..., 0]
    scaled = np.clip(total / np.percentile(total, 99.5), 0, 1)
    return np.round(scaled * 255).astype(np.uint8), overview_volume.level


def _read_tile(volume: Volume, tile: Tile, channel: int, executor: ThreadPoolExecutor) -> np.ndarray:
    """One channel of the tile in every section, as (section, y, x). Zero outside the image."""
    inside_height, inside_width = inside_image(volume, tile)

    def read_section(section: int) -> np.ndarray:
        return volume.read_region(section, tile.x, tile.y, inside_width, inside_height, channel=channel)

    tile_data = np.zeros((len(volume), tile.height, tile.width), dtype=volume.dtype)
    for section, region in enumerate(executor.map(read_section, range(len(volume)))):
        tile_data[section, :inside_height, :inside_width] = region[..., 0]
    return tile_data


def _level_sums(volume: Volume, tiles: list[Tile], channels: list[int], section_means: np.ndarray, masks: np.ndarray, mask_level: int, device: str, executor: ThreadPoolExecutor) -> tuple[dict, dict]:
    """Curves of one level over all its tiles, and each tile's curves."""
    side = tiles[0].width

    # empty sums, arrays after the first tile
    product_sums = {}
    tile_curves = {}
    for channel in channels:
        product_sums[channel] = {"plane": 0.0, "z": 0.0}
        tile_curves[channel] = {direction: [] for direction in DIRECTIONS}
    pair_sums = {"plane": 0.0, "z": 0.0}

    for tile in tqdm(tiles, desc=f"acf level {volume.level}"):
        # pair counts
        tissue = tile_tissue(volume, masks, mask_level, tile)
        pair_plane, pair_z = pair_counts(tissue, device)
        pair_sums["plane"] += pair_plane
        pair_sums["z"] += pair_z

        # product sums of each channel, one channel in memory at a time
        for index, channel in enumerate(channels):
            channel_data = _read_tile(volume, tile, channel, executor)
            means = section_means[index]
            product_plane = xy_sums(masked_sections(channel_data, means, tissue, device), side, torch.float32, device)
            product_z = z_sums(masked_strips(channel_data, means, tissue, device), len(volume), torch.float32, device)
            product_sums[channel]["plane"] += product_plane
            product_sums[channel]["z"] += product_z

            curves = covariances(product_plane, product_z, pair_plane, pair_z)
            for direction, curve in curves.items():
                tile_curves[channel][direction].append(curve / curves["xy"][0])

            del channel_data

    # curves over all tiles
    level_covariances = {}
    for channel in channels:
        products = product_sums[channel]
        level_covariances[channel] = covariances(products["plane"], products["z"], pair_sums["plane"], pair_sums["z"])
        for direction in DIRECTIONS:
            tile_curves[channel][direction] = np.array(tile_curves[channel][direction])
    return level_covariances, tile_curves


def autocorrelation(volume: Volume, output_path, *, levels=None, channels=None, nuclear_channel: int | None = None, mask_level: int | None = None, tile_size: int = 1024, max_tiles: int | None = None, device: str = "cuda", n_workers: int = 6) -> AutocorrelationResult:
    """Autocorrelation of each channel in tissue, over several pyramid levels joined into one curve per direction.
    Every level covers the same tissue: all of it, or with max_tiles, that of max_tiles random finest tiles."""
    if levels is None: levels = range(volume.level, volume.n_levels)
    levels = sorted(levels)
    if channels is None: channels = list(range(volume.shape[3]))
    if mask_level is None: mask_level = volume.n_levels - 1

    finest = levels[0]
    level_volumes = {level: volume.at_level(level) for level in levels}

    while len(levels) > 1 and max(level_volumes[levels[-2]].shape[1:3]) <= tile_size:
        levels.pop()

    for level, next_level in pairwise(levels):
        factor = 2 ** (next_level - level)
        if tile_size < 2 * SWITCH_PIXELS * factor: raise ValueError(f"tile_size must be at least {2 * SWITCH_PIXELS * factor} to go from level {level} to {next_level}")

    if mask_level < levels[-1]: raise ValueError(f"mask_level must be at least the coarsest level used, {levels[-1]}")

    # tissue masks
    print("building tissue masks")
    mask_volume = volume.at_level(mask_level)
    masks = tissue_masks(mask_volume, nuclear_channel)
    coverage = masks.mean(axis=0)

    # average brightness of each section
    print("computing section means")
    section_means = _section_means(mask_volume, channels, masks)

    # background of the tile maps
    print("building the overview")
    overview_channel = nuclear_channel
    if overview_channel is None:
        overview_channel = channels[0]
    overview, overview_level = _overview(level_volumes[finest], overview_channel)

    # quick run: only the tissue of a few random finest tiles, at every level
    if max_tiles is not None:
        finest_tiles = grid_tiles(level_volumes[finest], masks, mask_level, tile_size)
        if max_tiles < len(finest_tiles):
            rng = np.random.default_rng(SEED)
            indices = rng.choice(len(finest_tiles), size=max_tiles, replace=False)
            chosen = [finest_tiles[index] for index in indices]
            masks = keep_tiles(level_volumes[finest], masks, mask_level, chosen)

    # tiles of each level
    print("placing tiles")
    tiles = {}
    for level in levels:
        tiles[level] = grid_tiles(level_volumes[level], masks, mask_level, tile_size)
        if not tiles[level]: raise ValueError(f"level {level}: no tissue found")

    # sums over the tiles, finest level first
    print("summing the levels")
    level_covariances = {}
    tile_curves = {}
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for level in levels:
            level_covariances[level], tile_curves[level] = _level_sums(
                level_volumes[level], tiles[level], channels, section_means, masks, mask_level, device, executor)

    # scale the curves by the finest variance, measured on the same tissue
    print("building curves")
    profiles = {}
    for level in levels:
        profiles[level] = {direction: {} for direction in DIRECTIONS}
        for channel in channels:
            variance = level_covariances[level][channel]["xy"][0]
            if not np.isfinite(variance) or variance <= 0: raise ValueError(f"level {level}, channel {channel}: zero or invalid variance")
            finest_variance = level_covariances[finest][channel]["xy"][0]
            for direction in DIRECTIONS:
                curve = level_covariances[level][channel][direction] / finest_variance
                spacing = level_volumes[level].xy_spacing_um
                if direction == "z":
                    spacing = volume.z_spacing_um
                lags = np.arange(len(curve)) * spacing
                profiles[level][direction][channel] = Profile(lags, curve, spacing, tile_curves[level][channel][direction] * variance / finest_variance)

    # saving
    print("saving")
    meta = {
        "channels": channels,
        "levels": levels,
        "nuclear_channel": nuclear_channel,
        "mask_level": mask_level,
        "tile_size": tile_size,
        "max_tiles": max_tiles,
        "overview_level": overview_level,
        "xy_spacing_um": level_volumes[finest].xy_spacing_um,
        "z_spacing_um": volume.z_spacing_um,
        "n_sections": len(volume),
        "source_folder": os.path.dirname(volume.paths[0]),
    }

    tile_rows = {level: np.array(tiles[level]) for level in levels}
    result = AutocorrelationResult.from_levels(profiles, tile_rows, coverage, overview, meta)
    result.save(output_path)
    return result
