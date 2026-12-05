import numpy as np

from .analysis.acf import level_ranges

LEVEL_COLORS = ("#222222", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#8B0000", "#7F7F7F")
MODEL_STYLES = {"single": ("#2a78d6", "--"), "double": ("#eb6834", ":"), "triple": ("#1baf7a", "-.")}
ONE_OVER_E_COLOR = "#c62828"


def _one_over_e(lags, curve):
    """Distance where the curve first drops below 1/e, interpolated between the two samples around it."""
    threshold = np.exp(-1)
    below = np.flatnonzero(curve < threshold)
    if len(below) == 0 or below[0] == 0:
        return np.nan
    after = below[0]
    before = after - 1
    fraction = (curve[before] - threshold) / (curve[before] - curve[after])
    return float(lags[before] + fraction * (lags[after] - lags[before]))


def _level_segments(result, direction, channel):
    """The joined curve split by the level in charge of each distance: {level: (lags, curve)}. Each segment starts at
    the last point of the one before, so the line is continuous."""
    joined = getattr(result, direction)[channel]
    spacings = {level: result.levels[level][direction][channel].spacing_um for level in result.levels}
    segments = {}
    for level, (start, stop) in level_ranges(spacings).items():
        used = np.flatnonzero((joined.lags_um >= start) & (joined.lags_um < stop))
        first = max(used[0] - 1, 0)
        end = used[-1] + 1
        segments[level] = (joined.lags_um[first:end], joined.measured_curve[first:end])
    return segments


def _draw_fits(ax, lags, model_fits, best):
    """Every model, faint so the measured curves stay in front; the best one (lowest AIC) thicker."""
    for model, model_fit in model_fits.items():
        if model_fit.status == "failed":
            continue
        # the fits leave out distance 0, where every model is 1
        curve = np.concatenate(([1.0], model_fit.fitted_curve))
        color, style = MODEL_STYLES[model]
        if model == best.model:
            ax.plot(lags, curve, color=color, ls=style, lw=1.4, alpha=0.55, label=f"{model} fit (best)")
        else:
            ax.plot(lags, curve, color=color, ls=style, lw=1.0, alpha=0.3, label=f"{model} fit")


def _style_curve_axes(ax, linthresh, max_distance, title):
    ax.axhline(np.exp(-1), color=ONE_OVER_E_COLOR, ls=":", lw=1)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xscale("symlog", base=10, linthresh=linthresh, linscale=0.3)
    ax.set_xlim(0, max_distance)
    ax.set_ylim(-0.1, 1.05)
    ax.grid(alpha=0.25)
    ax.set_xlabel("distance (µm)")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")


def _format_length(length_um):
    if length_um >= 100:
        return f"{length_um:.0f}"
    return f"{length_um:.3g}"


def _fit_rows(fits, channel):
    """Table rows of the XY and Z fits, and the indices of the best rows (row 0 is the header)."""
    rows = []
    best_rows = []
    for direction, name in (("xy", "XY radial"), ("z", "Z cut")):
        best = fits.best(direction, channel)
        for model, model_fit in getattr(fits, direction)[channel].items():
            if model_fit.status == "failed":
                rows.append([name, model, "failed", "", "", ""])
                continue
            lengths = " / ".join(_format_length(length) for length in model_fit.lengths_um)
            weights = " / ".join(f"{weight:.2f}" for weight in model_fit.weights)
            rows.append([name, model, lengths, weights,
                         f"{model_fit.r_squared:.4f}", f"{model_fit.aic - best.aic:+.0f}"])
            if model == best.model:
                best_rows.append(len(rows))
    return rows, best_rows


def _draw_tile_maps(fig, cell, result):
    """One map per level: its tile borders over the overview, with the tissue in green."""
    import matplotlib.pyplot as plt

    meta = result.meta
    levels = sorted(result.levels)
    overview_level = meta["overview_level"]
    overview_height, overview_width = result.overview.shape

    # the more sections are tissue at a point, the stronger the green
    coverage = result.coverage
    shade = np.zeros(coverage.shape + (4,))
    shade[..., 1] = 0.5
    shade[..., 3] = 0.45 * coverage
    overview_pixels_per_mask_pixel = 2.0 ** (meta["mask_level"] - overview_level)
    shade_extent = (-0.5, coverage.shape[1] * overview_pixels_per_mask_pixel - 0.5,
                    coverage.shape[0] * overview_pixels_per_mask_pixel - 0.5, -0.5)

    map_grid = cell.subgridspec(1, len(levels))
    for index, level in enumerate(levels):
        ax = fig.add_subplot(map_grid[0, index])
        ax.imshow(result.overview, cmap="gray_r", alpha=0.8)
        ax.imshow(shade, extent=shade_extent, interpolation="nearest")
        overview_pixels_per_level_pixel = 2.0 ** (level - overview_level)
        tiles = result.tiles[level]
        right = overview_width
        bottom = overview_height
        for x, y, width, height in tiles * overview_pixels_per_level_pixel:
            ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), width, height, fill=False, edgecolor=LEVEL_COLORS[index], lw=1.5))
            right = max(right, x + width)
            bottom = max(bottom, y + height)
        # coarse tiles can reach past the image
        ax.set_xlim(-0.5, right - 0.5)
        ax.set_ylim(bottom - 0.5, -0.5)
        ax.set_axis_off()
        spacing = meta["xy_spacing_um"] * 2 ** (level - levels[0])
        ax.set_title(f"{spacing:.3g} µm/px, {len(tiles)} tiles", loc="left")


def plot_autocorrelation(fits, *, channel_names=None):
    """One row per channel: the joined XY, X / Y and Z curves, coloured by the level in charge of each distance,
    with their fits, and a table of the fits. Below, the tiles used at each level."""
    import matplotlib.pyplot as plt

    result = fits.result
    levels = sorted(result.levels)
    finest = levels[0]
    names = channel_names
    if names is None:
        names = {c: f"ch {c}" for c in fits.channels}
    n_channels = len(fits.channels)
    channel_row_height = 5
    map_row_height = 12
    fig = plt.figure(figsize=(40, channel_row_height * n_channels + map_row_height), layout="constrained")
    grid = fig.add_gridspec(n_channels + 1, 4, width_ratios=[1, 1, 1, 0.6],
                            height_ratios=[channel_row_height] * n_channels + [map_row_height])

    for row, channel in enumerate(fits.channels):
        xy_ax = fig.add_subplot(grid[row, 0])
        cut_ax = fig.add_subplot(grid[row, 1])
        z_ax = fig.add_subplot(grid[row, 2])
        table_ax = fig.add_subplot(grid[row, 3])
        xy = result.xy[channel]
        z = result.z[channel]

        segments = {}
        for direction in ("xy", "x", "y"):
            segments[direction] = _level_segments(result, direction, channel)
        for index, level in enumerate(levels):
            color = LEVEL_COLORS[index]
            spacing = result.levels[level]["xy"][channel].spacing_um
            n_tiles = len(result.tiles[level])
            lags, curve = segments["xy"][level]
            xy_ax.plot(lags, curve, color=color, lw=1.8, label=f"{spacing:.3g} µm/px · {n_tiles} tiles")
            lags, curve = segments["x"][level]
            cut_ax.plot(lags, curve, color=color, lw=1.8)
            lags, curve = segments["y"][level]
            cut_ax.plot(lags, curve, color=color, lw=1.8, ls="--")
        cut_ax.plot([], [], color="#555555", label="X cut")
        cut_ax.plot([], [], color="#555555", ls="--", label="Y cut")
        z_ax.plot(z.lags_um, z.measured_curve, color=LEVEL_COLORS[0], lw=1.8, marker="o", ms=4,
                  label=f"{z.spacing_um:.3g} µm between sections")

        for ax, direction in ((xy_ax, "xy"), (z_ax, "z")):
            finest_profile = result.levels[finest][direction][channel]
            band = np.nanpercentile(finest_profile.tiles_curves, [10, 90], axis=0)
            ax.fill_between(finest_profile.lags_um, band[0], band[1], color=LEVEL_COLORS[0], alpha=0.12, lw=0,
                            label="finest level, 10–90% of tiles")

        _draw_fits(xy_ax, xy.lags_um, fits.xy[channel], fits.best("xy", channel))
        _draw_fits(z_ax, z.lags_um, fits.z[channel], fits.best("z", channel))

        # same distance axis on all three, so XY and Z sizes compare directly
        linthresh = min(xy.spacing_um, z.spacing_um)
        finite = np.flatnonzero(np.isfinite(xy.measured_curve))
        max_distance = float(xy.lags_um[finite[-1]])
        xy_size = _format_length(_one_over_e(xy.lags_um, xy.measured_curve))
        x_size = _format_length(_one_over_e(result.x[channel].lags_um, result.x[channel].measured_curve))
        y_size = _format_length(_one_over_e(result.y[channel].lags_um, result.y[channel].measured_curve))
        z_size = _format_length(_one_over_e(z.lags_um, z.measured_curve))
        _style_curve_axes(xy_ax, linthresh, max_distance, f"{names[channel]} XY radial · 1/e {xy_size} µm")
        _style_curve_axes(cut_ax, linthresh, max_distance, f"{names[channel]} X / Y cuts · 1/e X {x_size} µm, Y {y_size} µm")
        _style_curve_axes(z_ax, linthresh, max_distance, f"{names[channel]} Z cut · 1/e {z_size} µm (finest level)")
        xy_ax.set_ylabel("correlation")

        table_ax.set_axis_off()
        rows, best_rows = _fit_rows(fits, channel)
        table = table_ax.table(cellText=rows, colLabels=["curve", "model", "sizes (µm)", "shares", "R²", "ΔAIC"],
                               cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1],
                               colWidths=[0.14, 0.1, 0.28, 0.26, 0.11, 0.11])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (table_row, _), cell in table.get_celld().items():
            cell.set_edgecolor("#dddddd")
            if table_row == 0 or table_row in best_rows:
                cell.set_text_props(weight="bold")
        table_ax.set_title(f"{names[channel]} fits of the joined curves (best AIC in bold)", loc="left")

    _draw_tile_maps(fig, grid[n_channels, :], result)
    meta = result.meta
    fig.suptitle(f"autocorrelation - tiles {meta['tile_size']} px, levels {levels}, "
                 f"XY spacing {meta['xy_spacing_um']:g} µm/px, Z spacing {meta['z_spacing_um']:g} µm", fontsize=10)
    return fig


def plot_cross_section(volume, direction="xz", index=None, stretch : float | None = 1.0):
    import matplotlib.pyplot as plt

    _, height, width, _ = volume.shape
    if index is None:
        index = (height if direction == "xz" else width) // 2

    image = volume.read_cross_section(direction, index)
    if image.shape[2] == 3:
        image = image / max(image.max(), 1)
    else:
        image = image.mean(axis=2)

    ratio = volume.z_spacing_um / volume.xy_spacing_um
    aspect = "auto" if stretch is None else ratio * stretch

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.imshow(image, aspect=aspect, interpolation="nearest",
              cmap=None if image.ndim == 3 else "gray")
    ax.set_xlabel("x (px)" if direction == "xz" else "y (px)")
    ax.set_ylabel("z (section)")
    scale = "filled" if stretch is None else f"z x{stretch:g} of true"
    ax.set_title(f"{direction} at {index}, Z spacing {volume.z_spacing_um:g} µm, "
                 f"XY spacing {volume.xy_spacing_um:g} µm/px, {scale}")
    fig.tight_layout()
    return fig


def plot_scores(results, *, metrics=("pearson", "ssim")):
    """One panel per metric: score against section gap, one line per method.

    `results` is {label: sweep_gaps output}. Error bars are the 95% interval on the mean,
    so two methods overlapping means the data cannot tell them apart.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 4.0),
                             squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for label, by_gap in results.items():
            gaps = sorted(by_gap)
            means, errors = [], []
            for gap in gaps:
                values = np.asarray(by_gap[gap][metric], dtype=float)
                values = values[np.isfinite(values)]
                means.append(values.mean() if len(values) else np.nan)
                errors.append(1.96 * values.std(ddof=1) / np.sqrt(len(values))
                              if len(values) > 1 else 0.0)
            ax.errorbar(gaps, means, yerr=errors, marker="o", ms=4, lw=1.6, capsize=3,
                        label=label)
        ax.set_title(metric, fontsize=11)
        ax.set_xlabel("gap between real sections (µm)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_coarse_scores(results, *, metrics=("pearson", "ssim")):
    """Plot coarse-graining scores, one line per interpolation method."""
    import matplotlib.pyplot as plt
    import numpy as np

    configurations = list(next(iter(results.values())))
    x = np.arange(len(configurations))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics), 4.0),
                             squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        for label, scores in results.items():
            samples = [np.asarray(scores[c][metric], dtype=float) for c in configurations]
            samples = [values[np.isfinite(values)] for values in samples]
            means = [values.mean() if len(values) else np.nan for values in samples]
            errors = [1.96 * values.std(ddof=1) / np.sqrt(len(values))
                      if len(values) > 1 else 0.0 for values in samples]
            ax.errorbar(x, means, yerr=errors, marker="o", capsize=3, label=label)
        ax.set_title(metric)
        ax.set_xticks(x, [f"σ={sigma:g} µm\n×{factor}" for sigma, factor in configurations])
        ax.set_xlabel("Gaussian blur and downsampling")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    return fig
