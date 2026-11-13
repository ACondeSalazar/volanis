import os
import shutil
from datetime import datetime as dt

import pyvips as pv

import volanis

print("import done")

#pv.cache_set_max(0)

# DATA = "../reduced_clean/"
# DATA = "../reduced8_tif/"
# DATA = "/media/T7/pi_playground/volanis/lsp22409/better"
DATA = "../lsp2409"
#DATA = "../breast_re"
OUTPUT = "./out/"
LEVEL = 0
GAPS = (2, 3, 4, 5, 6)
COARSE_GRAININGS = ((0, 1), (20, 1), (40, 2))
METRICS = ("pearson", "ssim", "wasserstein")

print("opening volume")

os.makedirs(OUTPUT, exist_ok=True)

#volume = volanis.reencode(DATA, "../breast_re", compression="deflate", xy_spacing_um=0.325, z_spacing_um=24)
#exit()
volume = volanis.open_volume(DATA, xy_spacing_um=0.28, z_spacing_um=0.28)
print("pyramids : ", volume.n_levels)
# shutil.rmtree("/media/T7/pi_playground/volanis/lsp22409/better", ignore_errors=True)
# volume = volanis.reencode(volume, "/media/T7/pi_playground/volanis/lsp22409/better", compression="deflate")

truth = volume.at_level(LEVEL)
print(truth.shape)

acf_path = os.path.join(OUTPUT, "autocorrelation.npz")

TILE_SIZE = 256


start = dt.now()
volanis.autocorrelation(
    truth,
    acf_path,
    tile_size=TILE_SIZE,
    max_tiles=None,
    channels=[0, 1, 2],
    device="cuda",
    nuclear_channel=1,
)
print("1st : ", (dt.now() - start).seconds)
fits = volanis.fit(acf_path)
volanis.plot_autocorrelation(fits).savefig(os.path.join(OUTPUT, "autocorrelationA.png"), dpi=150)
exit()
print("plotted")

start = dt.now()
volanis.autocorrelation(
    truth,
    acf_path,
    tile_size=TILE_SIZE,
    max_tiles=50,
    channels=[0],
    device="cuda",
    tissue_fraction=0.01,
    n_workers=1,
)
print("2th : ", (dt.now() - start).seconds)
fits = volanis.fit(acf_path)
volanis.plot_autocorrelation(fits).savefig(
    os.path.join(OUTPUT, "autocorrelationB.png"), dpi=150
)

volanis.plot_autocorrelation(fits).savefig(
    os.path.join(OUTPUT, "autocorrelation.png"), dpi=150
)
# volanis.plot_cross_section(truth, "xz").savefig(os.path.join(OUTPUT, "cross_section.png"), dpi=150)

exit()

methods = {
    "linear": lambda volume, folder, frames: volanis.interpolate_linear(
        volume, folder, frames_between=frames
    ),
    "mccann": lambda volume, folder, frames: volanis.interpolate_mccann(
        volume, folder, frames_between=frames, tile_size=128
    ),
}

gap_scores = {}
coarse_scores = {}

for name, interpolate in methods.items():
    folder = os.path.join(OUTPUT, name)

    gap_scores[name] = volanis.sweep_gaps(
        truth, folder, interpolate, GAPS, metrics=METRICS
    )

    coarse_scores[name] = volanis.sweep_coarse_graining(
        truth,
        os.path.join(folder, "coarse"),
        interpolate,
        3,
        COARSE_GRAININGS,
        metrics=METRICS,
    )

volanis.plot_scores(gap_scores, metrics=METRICS).savefig(
    os.path.join(OUTPUT, "gaps.png"), dpi=150
)

volanis.plot_coarse_scores(coarse_scores, metrics=METRICS).savefig(
    os.path.join(OUTPUT, "coarse.png"), dpi=150
)
