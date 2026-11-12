import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from tqdm import tqdm

from ..volume import Tile, Volume
from .sampling import footprint, inside_image, sample_tiles, tile_tissue, tissue_masks
from .sums import covariances, masked_sections, masked_strips, pair_counts, xy_sums, z_sums


SEED = 0  # seed for random numbers
DIRECTIONS = ("xy", "x", "y", "z")


@dataclass(frozen=True)
class Profile:
    """A curve by distance, and each tile's curve (None once joined)."""

    lags_um: np.ndarray
    measured_curve: np.ndarray
    spacing_um: float
    tiles_curves: np.ndarray | None


@dataclass(frozen=True)
class AutocorrelationResult:
    """Joined curves per direction and channel, and each level's curves."""

    xy: dict[int, Profile]
    x: dict[int, Profile]
    y: dict[int, Profile]
    z: dict[int, Profile]
    levels: dict[int, dict[str, dict[int, Profile]]]
    meta: dict

    @property
    def channels(self):
        return sorted(self.xy)

    @classmethod
    def from_levels(cls, levels: dict[int, dict[str, dict[int, Profile]]], meta: dict) -> "AutocorrelationResult":
        joined = _join_levels(levels)
        return cls(xy=joined["xy"], x=joined["x"], y=joined["y"], z=joined["z"], levels=levels, meta=meta)

    def save(self, path):
        # Only the levels are saved: the joined curves are rebuilt from them on load.
        arrays = {"meta": np.array(json.dumps(self.meta))}
        for level, level_profiles in self.levels.items():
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
            for level in meta["levels"]:
                levels[level] = {}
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
        return cls.from_levels(levels, meta)


def _join_levels(levels: dict[int, dict[str, dict[int, Profile]]]) -> dict[str, dict[int, Profile]]:
    """Joins the levels into one curve per direction: each level up to half its reach, then the next coarser one.
    Z uses the finest level."""
    sorted_levels = sorted(levels)
    finest = levels[sorted_levels[0]]
    joined = {"z": finest["z"]}
    for direction in ("xy", "x", "y"):
        joined[direction] = {}
        for channel, finest_profile in finest[direction].items():
            lag_parts = []
            curve_parts = []
            start = 0.0
            for index, level in enumerate(sorted_levels):
                profile = levels[level][direction][channel]
                stop = np.inf
                if index + 1 < len(sorted_levels):
                    stop = profile.lags_um[-1] / 2
                used = (profile.lags_um >= start) & (profile.lags_um < stop)
                lag_parts.append(profile.lags_um[used])
                curve_parts.append(profile.measured_curve[used])
                start = stop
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


def _read_tile(volume: Volume, tile: Tile, channel: int, executor: ThreadPoolExecutor) -> np.ndarray:
    """One channel of the tile in every section, as (section, y, x). Zero outside the image."""
    inside_height, inside_width = inside_image(volume, tile)

    def read_section(section: int) -> np.ndarray:
        return volume.read_region(section, tile.x, tile.y, inside_width, inside_height, channel=channel)

    tile_data = np.zeros((len(volume), tile.height, tile.width), dtype=volume.dtype)
    for section, region in enumerate(executor.map(read_section, range(len(volume)))):
        tile_data[section, :inside_height, :inside_width] = region[..., 0]
    return tile_data


def _tissue_variance(volume: Volume, tiles: list[Tile], channels: list[int], section_means: np.ndarray, masks: np.ndarray, mask_level: int, device: str, executor: ThreadPoolExecutor) -> dict[int, float]:
    """Per channel, mean squared difference to the section means in the tiles' tissue."""
    squares = {channel: 0.0 for channel in channels}
    pixels = 0
    for tile in tiles:
        tissue = tile_tissue(volume, masks, mask_level, tile)
        tissue_rows, tissue_columns = tissue
        # tissue pixels per mask column, then summed over the tile columns that use each mask column
        pixels += int(tissue_rows.sum(axis=(0, 1))[tissue_columns].sum())
        for index, channel in enumerate(channels):
            channel_data = _read_tile(volume, tile, channel, executor)
            for section in masked_sections(channel_data, section_means[index], tissue, device):
                squares[channel] += section.square().sum(dtype=torch.float64).item()
    return {channel: squares[channel] / pixels for channel in channels}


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


def autocorrelation(volume: Volume, output_path, *, levels=None, channels=None, nuclear_channel: int | None = None, mask_level: int | None = None, tile_size: int = 1024, max_tiles: int | None = 32, tissue_fraction: float = 0.1, device: str = "cuda", n_workers: int = 6) -> AutocorrelationResult:
    """Autocorrelation of each channel in tissue, over several pyramid levels joined into one curve per direction."""
    # default arguments
    if levels is None: levels = range(volume.level, volume.n_levels)
    levels = sorted(levels)
    if channels is None: channels = list(range(volume.shape[3]))
    if mask_level is None: mask_level = volume.n_levels - 1

    # checking tile size
    finest = levels[0]
    level_volumes = {level: volume.at_level(level) for level in levels}

    # A level that fits in one tile already sees all the tissue: coarser levels would add nothing.
    while len(levels) > 1 and max(level_volumes[levels[-2]].shape[1:3]) <= tile_size:
        levels.pop()
    _, finest_height, finest_width, _ = level_volumes[finest].shape
    # The finest tiles are read again at every coarser level, so they must lie inside the image and split into whole
    # pixels of the coarsest level.
    if tile_size > min(finest_width, finest_height): raise ValueError(f"level {finest}: tile_size is bigger than the image")
    total_factor = 2 ** (levels[-1] - finest)
    if tile_size % total_factor != 0: raise ValueError(f"tile_size must be a multiple of {total_factor} to reach level {levels[-1]}")
    # Each coarse pixel must lie in one mask pixel, so that a level and its footprints cover the same tissue.
    if mask_level < levels[-1]: raise ValueError(f"mask_level must be at least the coarsest level used, {levels[-1]}")

    # tissue masks
    print("building tissue masks")
    mask_volume = volume.at_level(mask_level)
    masks = tissue_masks(mask_volume, nuclear_channel)
    coverage = masks.mean(axis=0)

    # tiles of each level
    print("sampling tiles")
    tiles = {}
    for level in levels:
        _, height, width, _ = level_volumes[level].shape
        align = 1
        if level == finest:
            align = total_factor
        tiles[level] = sample_tiles(coverage, 2.0 ** (mask_level - level), align=align, extent=(height, width), tile_size=tile_size, max_tiles=max_tiles, tissue_fraction=tissue_fraction, seed=SEED)
        if not tiles[level]: raise ValueError(f"level {level}: no {tile_size}x{tile_size} tissue tile found, try lowering tissue_fraction or tile_size")

    print("computing section means")
    section_means = _section_means(mask_volume, channels, masks)

    # sums over the tiles, finest level first
    print("summing the levels")
    level_covariances = {}
    tile_curves = {}
    kept_contrast = {}
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for level in levels:
            level_covariances[level], tile_curves[level] = _level_sums(
                level_volumes[level], tiles[level], channels, section_means, masks, mask_level, device, executor)
            if level == finest:
                continue

            # Contrast kept by this level: its variance over the finest variance, both on the finest tiles' tissue.
            footprints = [footprint(tile, 2 ** (level - finest)) for tile in tiles[finest]]
            footprint_variances = _tissue_variance(level_volumes[level], footprints, channels, section_means, masks, mask_level, device, executor)
            kept_contrast[level] = {}
            for channel in channels:
                kept_contrast[level][channel] = footprint_variances[channel] / level_covariances[finest][channel]["xy"][0]

    # curves relative to the finest variance
    print("building curves")
    profiles = {}
    for level in levels:
        profiles[level] = {direction: {} for direction in DIRECTIONS}
        for channel in channels:
            variance = level_covariances[level][channel]["xy"][0]
            if not np.isfinite(variance) or variance <= 0: raise ValueError(f"level {level}, channel {channel}: zero or invalid variance")
            kept = 1.0
            if level != finest:
                kept = kept_contrast[level][channel]
            for direction in DIRECTIONS:
                curve = level_covariances[level][channel][direction] / variance * kept
                spacing = level_volumes[level].xy_spacing_um
                if direction == "z":
                    spacing = volume.z_spacing_um
                lags = np.arange(len(curve)) * spacing
                profiles[level][direction][channel] = Profile(lags, curve, spacing, tile_curves[level][channel][direction] * kept)

    # saving
    print("saving")
    meta = {
        "channels": channels,
        "levels": levels,
        "nuclear_channel": nuclear_channel,
        "mask_level": mask_level,
        "tile_size": tile_size,
        "max_tiles": max_tiles,
        "tissue_fraction": float(tissue_fraction),
        "tiles": tiles,
        "kept_contrast": kept_contrast,
        "xy_spacing_um": level_volumes[finest].xy_spacing_um,
        "z_spacing_um": volume.z_spacing_um,
        "n_sections": len(volume),
        "source_folder": os.path.dirname(volume.paths[0]),
    }

    result = AutocorrelationResult.from_levels(profiles, meta)
    result.save(output_path)
    return result
