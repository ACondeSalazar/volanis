# volanis

## Installation

Run from the project folder:

```sh
# For GPU support, install a CUDA build of PyTorch FIRST:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e .
# To use McCann interpolation and Wasserstein evaluation:
pip install -e ".[ot]"
```

## Reencode TIFFs

Put your aligned TIFF sections in one folder, numbered in section order.
(All sections must have the same dimensions, channels, and data type)
Save them as tiled, pyramidal TIFFs in a new folder, one page per channel:

```python
import volanis

encoded = volanis.reencode("raw_slices", "slices", xy_spacing_um=0.14, z_spacing_um=0.28)
```

104 pyramidal TIFFs saved in `slices/`.

## Open a volume

```python
from pathlib import Path
import volanis

Path("output").mkdir(exist_ok=True)
volume = volanis.open_volume(
    "slices",
    xy_spacing_um=0.14,  # XY pixel size in µm
    z_spacing_um=0.28,   # Space between sections in µm
)
```

`volume.shape = (104, 11008, 13824, 3)`

### Use a lower resolution

Use `at_level()` to select a TIFF pyramid level.

```python
reduced = volume.at_level(2)  # Level 0: full resolution, 1: half, 2: quarter
```

`reduced.shape = (104, 2752, 3456, 3)`; XY spacing: 0.56 µm.

Use `coarsen()` to choose a downsampling factor and optional Gaussian blur at the current resolution.

```python
coarse = volume.coarsen(
    sigma_um=2.0,  # Gaussian blur sigma in µm, 0 for no blur
    factor=2,      # XY downsampling factor, 1 for no downsampling
)
```

`coarse.shape = (104, 5504, 6912, 3)`; XY spacing: 0.28 µm.

![Resolution comparison](examples/outputs/resolution_comparison.png)

Both update XY spacing and leave Z unchanged.
Use `reduced` or `coarse` instead of `volume` to experiment on lower resolution.

## Plot a cross-section

```python
figure = volanis.plot_cross_section(
    volume,
    direction="xz",  # "xz" or "yz"
    index=None,      # Position in pixel, None for the centre
    stretch=1.0,     # Z stretch relative to the true aspect ratio, None to fill the figure
)
figure.savefig("output/cross_section.png")
```

![XZ cross-section](examples/outputs/cross_section.png)

## Autocorrelation

```python
result = volanis.autocorrelation(
    volume,
    "output/autocorrelation.npz",
    channels=[0],       # First channel only, channels=None for all channels
    nuclear_channel=1,  # Channel for the tissue mask (Hoechst), None for the whole image
    tile_size=1024,     # Tile size in pixel, the same at every pyramid level
    max_tiles=None,     # Random tiles per channel, None for all tissue
    device="cuda",
)
fits = volanis.fit(result)
figure = volanis.plot_autocorrelation(fits)
figure.savefig("output/autocorrelation.png")
```

One curve per direction (XY, X / Y, Z) and channel, joined over the pyramid levels, with single, double and triple fits.

![Autocorrelation](examples/outputs/autocorrelation.png)

Load saved curves:

```python
result = volanis.AutocorrelationResult.load("output/autocorrelation.npz")
fits = volanis.fit(result)
```

## Interpolation

### Basic linear interpolation

```python
volanis.interpolate_linear(
    volume,
    "output/linear",   # Output folder
    frames_between=3,  # Number of new sections to insert between each pair
)
```

413 TIFFs saved, new Z spacing is 0.07 µm.

![Linear interpolation](examples/outputs/linear.png)

### McCann interpolation

Requires the `ot` installation option !!

```python
volanis.interpolate_mccann(
    volume,
    "output/mccann",   # Output folder
    frames_between=3,  # Number of sections to insert between each pair
    tile_size=128,     # Tile size in pixel
    channels=[0],      # First channel only, channels=None for all channels
)
```

413 TIFFs saved, new Z spacing is 0.07 µm.

## Reconstruction scoring

Keep every fourth section, reconstruct the missing three, and compare with the originals:

```python
sparse = reduced.prune(4) # return a copy of the volume with 1 section out of 4
volanis.interpolate_linear(sparse, "output/evaluation", frames_between=3)

reconstructed = volanis.open_volume(
    "output/evaluation",
    xy_spacing_um=reduced.xy_spacing_um,
    z_spacing_um=reduced.z_spacing_um,
)
scores = volanis.score_reconstruction(
    reduced,
    reconstructed,
    keep_every=4,                # Same value as prune
    channel=0,                   # Channel to compare
    metrics=("pearson", "ssim", "wasserstein"),  # Metrics to compute, "wasserstein" requires the ot option
)
print(scores)
```

75 reconstructed sections scored.

```text
{
    'index':       [1, 2, 3, ...],
    'pearson':     [0.94273, 0.87463, 0.92357, ...],
    'ssim':        [0.97092, 0.93816, 0.96105, ...],
    'wasserstein': [11.81522, 13.76488, 11.19784, ...]
}
```

## Sweeps 

Define the interpolation method to use:

```python
def interpolate(sparse, folder, frames):
    volanis.interpolate_linear(sparse, folder, frames_between=frames)
```

Or use McCann:

```python
def interpolate(sparse, folder, frames):
    volanis.interpolate_mccann(sparse, folder, frames_between=frames)
```

### Section gaps

```python
metrics = ("pearson", "ssim")

gap_scores = volanis.sweep_gaps(
    reduced,
    "output/gap_sweep",
    interpolate,
    keep_everys=(2, 4, 8),  # Keep every 2nd, 4th, then 8th section
    channel=0,             # Channel to compare
    metrics=metrics,
)
volanis.plot_scores({"linear": gap_scores}, metrics=metrics).savefig("output/gap_scores.png")
```

![Section-gap scores](examples/outputs/gap_scores.png)

### Coarse-graining

```python
metrics = ("pearson", "ssim")

coarse_scores = volanis.sweep_coarse_graining(
    reduced,
    "output/coarse_sweep",
    interpolate,
    keep_every=4,  # Keep every fourth section
    coarse_grainings=((0, 1), (1, 2), (2, 4)),  # Pairs of (blur sigma in µm, downsampling factor)
    channel=0,     # Channel to compare, starting at 0
    metrics=metrics,
)
volanis.plot_coarse_scores({"linear": coarse_scores}, metrics=metrics).savefig("output/coarse_scores.png")
```

![Coarse-graining scores](examples/outputs/coarse_scores.png)

## More examples

- [Volume access and coarse graining](examples/volume.py)
- [Autocorrelation](examples/autocorrelation.py)
- [Interpolation](examples/interpolation.py)
- [Reconstruction scoring](examples/evaluate.py)
- [Section gap and coarse graining sweeps](examples/sweeps.py)
