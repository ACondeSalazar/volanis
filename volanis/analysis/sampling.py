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


def _under_tile(tile: Tile, scale: float) -> tuple[slice, slice]:
    """Mask rows and columns under the tile; scale is tile pixels per mask pixel."""
    # slicing stops at the mask's edge for a tile reaching past the image
    rows = slice(int(tile.y / scale), math.ceil((tile.y + tile.height) / scale))
    columns = slice(int(tile.x / scale), math.ceil((tile.x + tile.width) / scale))
    return rows, columns


def grid_tiles(volume: Volume, masks: np.ndarray, mask_level: int, tile_size: int) -> list[Tile]:
    """Tiles side by side over the image, the ones with tissue."""
    # same grid at every level, so tiles nest across levels
    _, height, width, _ = volume.shape
    scale = 2.0 ** (mask_level - volume.level)
    tissue = masks.any(axis=0)
    tiles = []
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            tile = Tile(x, y, tile_size, tile_size)
            rows, columns = _under_tile(tile, scale)
            if tissue[rows, columns].any():
                tiles.append(tile)
    return tiles


def keep_tiles(volume: Volume, masks: np.ndarray, mask_level: int, tiles: list[Tile]) -> np.ndarray:
    """Masks with tissue only under the tiles."""
    scale = 2.0 ** (mask_level - volume.level)
    region = np.zeros(masks.shape[1:], dtype=bool)
    for tile in tiles:
        rows, columns = _under_tile(tile, scale)
        region[rows, columns] = True
    return masks & region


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
