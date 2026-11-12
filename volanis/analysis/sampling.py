import math

import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter
from skimage.filters import threshold_otsu

from ..volume import Tile, Volume

MASK_BLUR_PX = 2.0  # in pixels of the mask's level, so the blur's physical size follows the chosen level
MASK_OTSU_FACTOR = 0.5


def tissue_masks(volume: Volume, channel: int | None) -> np.ndarray:
    """Tissue mask of each section from the nuclear channel. All tissue when channel is None."""
    depth, height, width, _ = volume.shape
    if channel is None:
        return np.ones((depth, height, width), dtype=bool)

    blurred = np.zeros((depth, height, width), dtype=np.float32)
    for section in range(depth):
        image = volume.read_region(section, 0, 0, width, height, channel=channel)[..., 0]
        blurred[section] = gaussian_filter(image.astype(np.float32), MASK_BLUR_PX)
    threshold = MASK_OTSU_FACTOR * threshold_otsu(blurred)

    masks = np.zeros((depth, height, width), dtype=bool)
    for section in range(depth):
        masks[section] = binary_fill_holes(blurred[section] > threshold)
    return masks


def _axis_starts(start: int, stop: int, extent: int, tile_size: int, align: int) -> list[int]:
    """Tile starts along one axis, every half tile."""
    # A span shorter than a tile gets one tile centred on it, inside the image when the image is big enough.
    if stop - start < tile_size:
        start = max(0, min((start + stop - tile_size) // 2, extent - tile_size))
        stop = start + tile_size

    last = stop - tile_size
    starts = list(range(start, last, tile_size // 2))
    starts.append(last)

    aligned = set()
    for position in starts:
        aligned.add(position // align * align)
    return sorted(aligned)


def sample_tiles(coverage: np.ndarray, scale: float, *, align: int, extent: tuple[int, int], tile_size: int, max_tiles: int | None, tissue_fraction: float, seed: int) -> list[Tile]:
    """Random tiles over the tissue, each with at least tissue_fraction tissue."""
    occupied_rows = np.flatnonzero(coverage.any(axis=1))
    occupied_columns = np.flatnonzero(coverage.any(axis=0))
    if len(occupied_rows) == 0:
        return []

    height, width = extent
    top = int(occupied_rows[0] * scale)
    bottom = min(math.ceil((occupied_rows[-1] + 1) * scale), height)
    left = int(occupied_columns[0] * scale)
    right = min(math.ceil((occupied_columns[-1] + 1) * scale), width)
    y_starts = _axis_starts(top, bottom, height, tile_size, align)
    x_starts = _axis_starts(left, right, width, tile_size, align)

    rng = np.random.default_rng(seed)
    tiles = []
    for index in rng.permutation(len(y_starts) * len(x_starts)):
        row, column = divmod(int(index), len(x_starts))
        y = y_starts[row]
        x = x_starts[column]
        # Mask pixels under the tile; slicing stops at the mask's edge for a tile reaching past the image.
        rows = slice(int(y / scale), math.ceil((y + tile_size) / scale))
        columns = slice(int(x / scale), math.ceil((x + tile_size) / scale))
        tissue = float(coverage[rows, columns].mean())
        if tissue > 0 and tissue >= tissue_fraction:
            tiles.append(Tile(x, y, tile_size, tile_size))
            if max_tiles is not None and len(tiles) == max_tiles:
                break
    return tiles


def footprint(tile: Tile, factor: int) -> Tile:
    """The tile's area at a level factor times coarser."""
    return Tile(tile.x // factor, tile.y // factor, tile.width // factor, tile.height // factor)


def inside_image(volume: Volume, tile: Tile) -> tuple[int, int]:
    """Height and width of the tile's part inside the image."""
    _, height, width, _ = volume.shape
    return min(tile.height, height - tile.y), min(tile.width, width - tile.x)


def _mask_indices(start: int, count: int, tile_pixels_per_mask_pixel: float, mask_size: int) -> np.ndarray:
    """Mask pixel under each tile pixel, along one axis."""
    centres = start + np.arange(count) + 0.5
    indices = (centres / tile_pixels_per_mask_pixel).astype(int)
    # The mask's level can round its size down, so the last tile pixels may fall just past its edge.
    return np.minimum(indices, mask_size - 1)


def tile_tissue(volume: Volume, masks: np.ndarray, mask_level: int, tile: Tile) -> tuple[np.ndarray, np.ndarray]:
    """Tissue under the tile, no tissue outside the image. Only rows are expanded to the tile's size, as
    (section, tile row, mask column); the mask column under each tile column comes second."""
    tile_pixels_per_mask_pixel = 2.0 ** (mask_level - volume.level)
    rows = _mask_indices(tile.y, tile.height, tile_pixels_per_mask_pixel, masks.shape[1])
    columns = _mask_indices(tile.x, tile.width, tile_pixels_per_mask_pixel, masks.shape[2])
    inside_height, inside_width = inside_image(volume, tile)

    # The mask columns under the tile, plus one without tissue for the tile columns outside the image.
    first_column = columns[0]
    last_column = columns[-1]
    tissue_rows = np.zeros((len(masks), tile.height, last_column - first_column + 2), dtype=bool)
    tissue_rows[:, :inside_height, :-1] = np.take(masks[:, :, first_column : last_column + 1], rows[:inside_height], axis=1)
    tissue_columns = columns - first_column
    tissue_columns[inside_width:] = last_column - first_column + 1
    return tissue_rows, tissue_columns
