from collections.abc import Iterable, Iterator
from functools import lru_cache

import numpy as np
import torch
from scipy.fft import next_fast_len

STRIP_ROWS = 64  # tile rows on the device at once for the Z sums, does not affect results


@lru_cache(maxsize=1)
def _ring_index(side: int) -> np.ndarray:
    """Distance of each pixel to the centre, rounded."""
    center = side // 2
    rows, columns = np.indices((side, side))
    return np.rint(np.hypot(rows - center, columns - center)).astype(np.int32).ravel()


def _radial_average(plane: np.ndarray) -> np.ndarray:
    """Mean at each distance from the centre, ignoring NaN."""
    side = plane.shape[0]
    max_radius = side // 2
    values = plane.ravel()
    finite = np.isfinite(values)
    finite_rings = _ring_index(side)[finite]

    counts = np.bincount(finite_rings, minlength=max_radius + 1)[: max_radius + 1]
    sums = np.bincount(finite_rings, weights=values[finite], minlength=max_radius + 1)[: max_radius + 1]
    average = np.full(max_radius + 1, np.nan)
    np.divide(sums, counts, out=average, where=counts > 0)
    return average


def xy_sums(sections: Iterable[torch.Tensor], side: int, dtype: torch.dtype, device: str) -> np.ndarray:
    """Sum of pixel pair products at each XY offset, offset zero at the centre."""
    # Padding by half a side keeps offsets up to half a side from wrapping around.
    padded = next_fast_len(side + side // 2)
    power = torch.zeros((padded, padded // 2 + 1), dtype=dtype, device=device)
    for section in sections:
        power += torch.fft.rfft2(section.to(dtype), s=(padded, padded)).abs().square_()

    plane = torch.fft.fftshift(torch.fft.irfft2(power, s=(padded, padded)))
    center = padded // 2
    radius = side // 2
    plane = plane[center - radius : center + radius + 1, center - radius : center + radius + 1]
    return plane.cpu().numpy().astype(np.float64)

def z_sums(strips: Iterable[torch.Tensor], depth: int, dtype: torch.dtype, device: str) -> np.ndarray:
    """Sum of pixel pair products at each Z distance."""
    max_lag = depth // 2
    # Padding by half the depth keeps lags up to half the depth from wrapping around.
    padded = next_fast_len(depth + max_lag)
    power = torch.zeros(padded // 2 + 1, dtype=dtype, device=device)
    for strip in strips:
        power += torch.fft.rfft(strip.to(dtype), n=padded, dim=0).abs().square_().sum(dim=(1, 2))
    return torch.fft.irfft(power, n=padded)[: max_lag + 1].cpu().numpy().astype(np.float64)

def masked_sections(channel: np.ndarray, means: np.ndarray, tissue: tuple[np.ndarray, np.ndarray], device: str) -> Iterator[torch.Tensor]:
    """Each section on the device, minus its mean, zero outside tissue."""
    tissue_rows, tissue_columns = tissue
    for section in range(len(channel)):
        values = torch.from_numpy(channel[section]).to(device).float()
        values -= float(means[section])
        values *= torch.from_numpy(tissue_rows[section]).to(device)[:, tissue_columns]
        yield values

def masked_strips(channel: np.ndarray, means: np.ndarray, tissue: tuple[np.ndarray, np.ndarray], device: str) -> Iterator[torch.Tensor]:
    """Strips of rows through all sections on the device, minus the section means, zero outside tissue."""
    tissue_rows, tissue_columns = tissue
    device_means = torch.from_numpy(means.astype(np.float32)).to(device)[:, None, None]
    for start in range(0, channel.shape[1], STRIP_ROWS):
        rows = slice(start, start + STRIP_ROWS)
        values = torch.from_numpy(channel[:, rows]).to(device).float()
        values -= device_means
        values *= torch.from_numpy(tissue_rows[:, rows]).to(device)[:, :, tissue_columns]
        yield values


def pair_counts(tissue: tuple[np.ndarray, np.ndarray], device: str) -> tuple[np.ndarray, np.ndarray]:
    """Number of tissue pixel pairs at each XY offset and Z distance."""
    tissue_rows, tissue_columns = tissue
    depth, side, _ = tissue_rows.shape
    sections = (torch.from_numpy(tissue_rows[section]).to(device)[:, tissue_columns] for section in range(depth))
    xy_counts = np.rint(xy_sums(sections, side, torch.float64, device)) # float32 gives incorrect results
    strips = (
        torch.from_numpy(tissue_rows[:, start : start + STRIP_ROWS]).to(device)[:, :, tissue_columns]
        for start in range(0, side, STRIP_ROWS)
    )
    z_counts = np.rint(z_sums(strips, depth, torch.float64, device))
    return xy_counts, z_counts


def covariances(product_plane: np.ndarray, product_z: np.ndarray, pair_plane: np.ndarray, pair_z: np.ndarray) -> dict[str, np.ndarray]:
    """XY, X, Y and Z curves: products divided by pair counts."""
    plane = np.full(product_plane.shape, np.nan)
    np.divide(product_plane, pair_plane, out=plane, where=pair_plane > 0)
    z_curve = np.full(product_z.shape, np.nan)
    np.divide(product_z, pair_z, out=z_curve, where=pair_z > 0)

    center = plane.shape[0] // 2
    return {
        "xy": _radial_average(plane),
        "x": plane[center, center:],
        "y": plane[center:, center],
        "z": z_curve,
    }


def fine_squares(channel: np.ndarray, means: np.ndarray, coarse_tissues: dict[int, tuple[np.ndarray, np.ndarray]], device: str) -> dict[int, float]:
    """For each coarser level, sum of squared differences to the section means, in that level's tissue."""
    depth, side, _ = channel.shape
    totals = {}
    for level in coarse_tissues:
        totals[level] = torch.zeros((), dtype=torch.float64, device=device)

    for section in range(depth):
        values = torch.from_numpy(channel[section]).to(device).float()
        values -= float(means[section])
        squares = values.square()
        for level, (coarse_rows, coarse_columns) in coarse_tissues.items():
            coarse_side = coarse_rows.shape[1]
            factor = side // coarse_side
            block_sums = squares.reshape(coarse_side, factor, coarse_side, factor).sum(dim=(1, 3))
            coarse_tissue = torch.from_numpy(coarse_rows[section]).to(device)[:, coarse_columns]
            totals[level] += (block_sums * coarse_tissue).sum(dtype=torch.float64)

    sums = {}
    for level, total in totals.items():
        sums[level] = total.item()
    return sums
