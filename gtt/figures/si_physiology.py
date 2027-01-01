#!/usr/bin/env python3
"""SI figures of the GTT physiology: fasting levels, clinical indices and hormone coupling.

fasting_levels       fasting insulin, C-peptide and glucagon (outputs/figures/si_fasting_levels)
device_vs_elisa      fasting levels and clinical indices from the device and from the ELISA blood samples
                     (si_indices_device_vs_elisa), and the area-based C-peptide disposition index
                     (si_disposition_index_device_vs_elisa)
associations         C-peptide–glucagon, insulin–C-peptide and insulin–glucagon trajectories, and the first two
                     correlations (si_cpeptide_glucagon_trajectories, si_cpeptide_glucagon_r,
                     si_insulin_cpeptide_trajectories, si_insulin_cpeptide_r, si_insulin_glucagon_trajectories); the
                     insulin–glucagon correlation is main-text Fig. 4g

Every figure is written as .pdf and .png.

Input   data/concentrations/concentration_timeseries.csv, data/raw/gtt_post_injection.csv

    python figures/si_physiology.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, FixedLocator
from scipy.stats import ttest_ind

from figure_style import (BAR_COLORS, INK, LABEL_SIZE, LZ, MARKERS, P_SIZE, PROFILES, RAT_LABEL_SIZE, RAT_LABELS, RATS,
                          RAW, REFERENCE, ZDF, bars, bracket, label_offsets, nominal_time, save, style_axis, use_arial)
from indices import GROUPS, SOURCES, clinical_indices, correlations


# ---- bar panels of the per-rat values ----

def index_figure(table, panels, stem, label_override=None):
    """One bar panel per (column, y label, x label, log values for the test) in panels; label_override places
    the label of a (column, rat) by hand."""
    fig, axes = plt.subplots(1, len(panels), figsize=(8.4 * len(panels), 8.1), squeeze=False)
    for ax, (column, ylabel, xlabel, use_log) in zip(axes.flat, panels):
        values = table[column].astype(float)
        top = float(values.max()) * 1.45
        ax.set_ylim(0, top)
        lz, zdf = bars(ax, values)
        for (x, color, _), rats in zip(BAR_COLORS, (LZ, ZDF)):
            ys = [float(values[rat]) for rat in rats]
            for rat, dx, y, (offset, ha, va) in zip(rats, (-0.13, 0.0, 0.13), ys, label_offsets(ys, top)):
                offset, ha, va = (label_override or {}).get((column, rat), (offset, ha, va))
                ax.scatter(x + dx, y, s=352.5, marker=MARKERS[rat], facecolor=color, edgecolor="white",
                           linewidth=1.7, zorder=5)
                ax.annotate(RAT_LABELS[rat], (x + dx, y), textcoords="offset points", xytext=offset, ha=ha, va=va,
                            fontsize=RAT_LABEL_SIZE, color=INK, zorder=6)
        ax.set_xlim(-0.48, 1.48)
        ax.set_xticks([0, 1], labels=["LZ", "ZDF"])
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.set_ylabel(ylabel, labelpad=14)
        ax.set_xlabel(xlabel, labelpad=16)
        style_axis(ax)
        a, b = (np.log(lz), np.log(zdf)) if use_log else (lz, zdf)
        bracket(ax, top * 0.90, top * 0.035, top * 0.905, float(ttest_ind(a, b).pvalue))
        print(f"  {ylabel}: LZ {', '.join(f'{v:.3g}' for v in lz)}; ZDF {', '.join(f'{v:.3g}' for v in zdf)}; "
              f"p = {ttest_ind(a, b).pvalue:.4f}")
    fig.subplots_adjust(left=min(0.052 * 4 / len(panels), 0.21), right=0.995 if len(panels) > 1 else 0.98,
                        bottom=0.235, top=0.965, wspace=0.30)
    save(fig, stem, bbox_inches="tight", facecolor="white")


def correlation_figure(r, xlabel, stem, label_at=None):
    """Bars of the per-rat r; label_at places the label of a rat by hand: (dx, dy) from its symbol, ha, va."""
    fig, ax = plt.subplots(figsize=(9.0, 8.1))
    lz, zdf = bars(ax, r)
    for (x, color, _), rats in zip(BAR_COLORS, (LZ, ZDF)):
        for dx, rat in zip((-0.13, 0.0, 0.13), rats):
            value = float(r[rat])
            ax.scatter(x + dx, value, s=352.5, marker=MARKERS[rat], facecolor=color, edgecolor="white",
                       linewidth=1.7, zorder=5)
            shift = 0.075 if value <= 0.82 else -0.10     # label above the symbol, below it near the top
            ldx, ldy, ha, va = (0.0, shift, "center", "bottom" if shift > 0 else "top")
            if rat == "Rat2":                             # below the low LZ R2 point
                ldx, ldy, va = -0.05, -0.105, "top"
            ldx, ldy, ha, va = (label_at or {}).get(rat, (ldx, ldy, ha, va))
            ax.text(x + dx + ldx, value + ldy, RAT_LABELS[rat], ha=ha, va=va, fontsize=23.25, color=INK, zorder=6)
    ax.axhline(0, color=REFERENCE, ls="--", lw=2.2, zorder=2)
    ax.set_xlim(-0.48, 1.48)
    ax.set_ylim(-1.12, 1.36)
    ax.set_xticks([0, 1], labels=["LZ", "ZDF"])
    ax.xaxis.set_minor_locator(FixedLocator([0.5]))
    ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_xlabel(xlabel, labelpad=14)
    ax.set_ylabel("Pearson r (t ≥ 0 min)", labelpad=18)
    style_axis(ax)
    p = float(ttest_ind(np.arctanh(lz), np.arctanh(zdf)).pvalue)
    bracket(ax, 1.06, 0.055, 1.08, p)
    print(f"  {xlabel}: LZ {', '.join(f'{v:.2f}' for v in lz)}; ZDF {', '.join(f'{v:.2f}' for v in zdf)}; "
          f"p = {p:.4f}")
    fig.subplots_adjust(left=0.205, right=0.93, bottom=0.24, top=0.975)
    extra = fig.get_default_bbox_extra_artists() + [ax.xaxis.label, ax.yaxis.label]
    save(fig, stem, bbox_inches="tight", bbox_extra_artists=extra, facecolor="white")


# ---- fasting levels ----

PANELS = [("insulin", "[Insulin] (pM)", "Fasting insulin", True),
          ("c_peptide", "[C-peptide] (pM)", "Fasting C-peptide", True),
          ("glucagon", "[Glucagon] (pM)", "Fasting glucagon", True)]
# labels placed by hand: LZ insulin R2 left of its symbol (clear of the error bar), ZDF glucagon R2 beside it
LABEL_OVERRIDE = {("insulin", "Rat2"): ((-24, 0), "right", "center"),
                  ("glucagon", "Rat8"): ((24, 2), "left", "center")}


def fasting_levels():
    """Fasting insulin, C-peptide and glucagon of the LZ and ZDF rats.

    Fasting value: the mean of the four pre-injection samples (t = -10 to -2.5 min) of the calibrated profile. Bars:
    group mean +/- SD, with each rat (R1–R3 within each group). p: two-sided Student's t-test on log values."""
    use_arial()
    profiles = pd.read_csv(PROFILES)
    pre = profiles[profiles.timepoint < 0].groupby("animal_id")
    fasting = pd.DataFrame({h: pre[f"{h}_predicted_pM"].mean() for h, *_ in PANELS}).loc[RATS]
    index_figure(fasting, PANELS, "si_fasting_levels", label_override=LABEL_OVERRIDE)


# ---- device versus ELISA ----

X_POSITIONS = {("LZ", "device"): 0.0, ("LZ", "elisa"): 0.78, ("ZDF", "device"): 2.0, ("ZDF", "elisa"): 2.78}
SOURCE_COLORS = {"LZ": BAR_COLORS[0][1:], "ZDF": BAR_COLORS[1][1:]}      # (fill, edge)
SOURCE_LABELS = {"device": "Device", "elisa": "ELISA"}
# (column, y label, x label, test scale, divisor, log y axis)
INDEX_PANELS = [("insulin_0", "Fasting insulin (pM)", "Fasting (T = 0)", "log", 1.0, True),
                ("homa_ir", "HOMA-IR", "Insulin resistance (fasting)", "log", 1.0, True),
                ("homa_beta", "HOMA-β (%)", "β-cell function (fasting)", "log", 1.0, True),
                ("quicki", "QUICKI", "Insulin sensitivity (fasting)", "raw", 1.0, False),
                ("matsuda", "Matsuda index", "Insulin sensitivity (dynamic)", "log", 1.0, False),
                ("insulin_glucagon_r", "Insulin–glucagon r", "Coupling during the GTT", "fisher_z", 1.0, False),
                ("c_peptide_0", "Fasting C-peptide (pM)", "Fasting (T = 0)", "log", 1.0, True),
                ("glucagon_0", "Fasting glucagon (pM)", "Fasting (T = 0)", "log", 1.0, False)]
DI_PANELS = [("s_30", "S$_{30}$ (pM/mM)", "Secretion term, 0–30 min", "log", 1.0, False),
             ("di_30", "DI$^{C}_{30}$", "0–30 min", "log", 1.0, False),
             ("di_60", "DI$^{C}_{60}$", "0–60 min", "log", 1.0, False),
             ("di_auc30", "DI$^{C,\\mathrm{AUC}}_{30}$ (×10$^{3}$)", "0–30 min, AUC only", "log", 1000.0, False)]


def transform(x, scale):
    return np.log(x) if scale == "log" else np.arctanh(x) if scale == "fisher_z" else x


def source_test(table, column, scale, source):
    """Two-sided Student's t-test of LZ against ZDF on the given scale (untransformed if a value is not positive)."""
    lz = table.loc[GROUPS["LZ"], f"{column}_{source}"].to_numpy(float)
    zdf = table.loc[GROUPS["ZDF"], f"{column}_{source}"].to_numpy(float)
    if scale == "log" and ((lz <= 0).any() or (zdf <= 0).any()):
        scale = "raw"
    return float(ttest_ind(transform(zdf, scale), transform(lz, scale)).pvalue)


def source_panel(ax, table, column, ylabel, xlabel, scale, divisor, log_axis):
    """Bars of the device (filled) and ELISA (hatched) values of each group, with each rat's two values joined."""
    values = {s: table[f"{column}_{s}"].astype(float) / divisor for s in SOURCES}
    for group in ("LZ", "ZDF"):
        fill, edge = SOURCE_COLORS[group]
        for source in SOURCES:
            v = values[source].loc[GROUPS[group]].to_numpy(float)
            x = X_POSITIONS[(group, source)]
            ax.bar(x, v.mean(), width=0.62, color=fill if source == "device" else "white",
                   alpha=0.34 if source == "device" else 1.0, edgecolor=edge, linewidth=3.0,
                   hatch="//" if source == "elisa" else None, zorder=2)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1), fmt="none", ecolor=INK, elinewidth=2.2, capsize=8.0,
                        capthick=2.2, zorder=3)
        for k, rat in enumerate(GROUPS[group]):
            dx = (k - 1) * 0.12
            xs = [X_POSITIONS[(group, "device")] + dx, X_POSITIONS[(group, "elisa")] + dx]
            ys = [values["device"][rat], values["elisa"][rat]]
            ax.plot(xs, ys, color="#9A9A9A", lw=1.6, zorder=4)
            ax.scatter(xs[0], ys[0], s=300, marker=MARKERS[rat], facecolor=fill, edgecolor="white", linewidth=1.6,
                       zorder=5)
            ax.scatter(xs[1], ys[1], s=300, marker=MARKERS[rat], facecolor="white", edgecolor=fill, linewidth=2.6,
                       zorder=5)
    every = np.concatenate([values[s].loc[GROUPS["LZ"] + GROUPS["ZDF"]].to_numpy(float) for s in SOURCES])
    if log_axis:
        ax.set_yscale("log")
        low, high = every.min() / 2.0, every.max() * 12.0
    else:
        span = every.max() - min(every.min(), 0.0)
        low = 0.0 if every.min() >= 0 else every.min() - 0.15 * span
        high = every.max() + 0.55 * span
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_ylim(low, high)
    if every.min() < 0:
        ax.axhline(0, color=REFERENCE, ls="--", lw=2.2, zorder=1)
    ax.set_xlim(-0.55, 3.33)
    ax.set_xticks([0.39, 2.39], labels=["LZ", "ZDF"])
    ax.set_ylabel(ylabel, labelpad=12)
    ax.set_xlabel(xlabel, labelpad=14)
    style_axis(ax)
    ax.tick_params(axis="x", which="minor", length=0)
    text = "\n".join(f"{SOURCE_LABELS[s]}: {p_text(source_test(table, column, scale, s))}" for s in SOURCES)
    ax.text(0.5, 0.975, text, transform=ax.transAxes, ha="center", va="top", fontsize=P_SIZE * 0.86, color=INK,
            linespacing=1.25)


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}" if p >= 0.1 else f"p = {p:.3f}"


def source_figure(table, panels, stem, ncols=4):
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(9.2 * ncols, 8.6 * nrows), squeeze=False)
    for ax, panel in zip(axes.flat, panels):
        source_panel(ax, table, *panel)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    handles = [Patch(facecolor=SOURCE_COLORS["LZ"][0], alpha=0.34, edgecolor=SOURCE_COLORS["LZ"][1], linewidth=3.0,
                     label="Device (QIRT-ELISA profile)"),
               Patch(facecolor="white", edgecolor=SOURCE_COLORS["LZ"][1], hatch="//", linewidth=3.0,
                     label="ELISA (blood samples)"),
               Line2D([], [], color="#9A9A9A", lw=1.6, label="same rat")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=LABEL_SIZE * 0.8,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=2.4)
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.08, top=0.9 if nrows == 2 else 0.84, wspace=0.36,
                        hspace=0.48)
    save(fig, stem, png_dpi=300, pdf_dpi="figure", bbox_inches="tight", facecolor="white")


def device_vs_elisa():
    """Fasting levels, clinical indices and the area-based C-peptide disposition index of the LZ and ZDF rats, from
    the device profiles (filled bars and symbols) and from the ELISA blood samples (hatched bars, open symbols).

    Bars: group mean +/- SD; grey lines join the two values of each rat (indices.py gives the definitions). p: two-sided
    Student's t-test of LZ against ZDF within each source, on log values, except QUICKI (untransformed) and the
    correlation (Fisher z)."""
    use_arial()
    table = clinical_indices(pd.read_csv(PROFILES), pd.read_csv(RAW))
    for column, *_ in INDEX_PANELS + DI_PANELS:
        print(f"  {column}: " + "; ".join(f"{s} LZ {table.loc[GROUPS['LZ'], f'{column}_{s}'].round(3).tolist()} "
                                           f"ZDF {table.loc[GROUPS['ZDF'], f'{column}_{s}'].round(3).tolist()}"
                                           for s in SOURCES))
    source_figure(table, INDEX_PANELS, "si_indices_device_vs_elisa")
    source_figure(table, DI_PANELS, "si_disposition_index_device_vs_elisa")


# ---- trajectories and correlations of two hormones ----

TITLES = dict(zip(LZ + ZDF, ["LZ R1", "LZ R2", "LZ R3", "ZDF R1", "ZDF R2", "ZDF R3"]))
PAGE_W, PAGE_H = 930.32 / 72.0, 566.075 / 72.0       # inches
TICK, LABEL, TITLE, CBAR_TICK, CBAR_LABEL, LEGEND = 22.0, 26.0, 26.0, 22.0, 24.0, 22.0
LINE_W, SPINE_W = 4.0, 1.9
# layout, inches
LEFT, CBAR_SPACE, YTICK_SPACE, CBAR_GAP = 0.50, 1.45, 0.98, 0.18
TOP, ROW_TITLE, XTICK_SPACE, BOTTOM = 0.06, 0.50, 0.52, 0.95


def set_round_axis(axis, set_lim, values, nbins):
    """Axis from one labelled tick to another, enclosing the data widened by 4% on each side (not below 0):
    the step is the smallest of 1, 2, 2.5, 5 x 10^k that covers the range in at most nbins intervals."""
    low, high = float(np.min(values)), float(np.max(values))
    pad = 0.04 * (high - low if high > low else max(abs(low), 1.0))
    lo, hi = max(low - pad, 0.0) if low >= 0 else low - pad, high + pad
    exponent = np.floor(np.log10((hi - lo) / nbins)) - 1
    for k in np.arange(exponent, exponent + 4):
        for mantissa in (1.0, 2.0, 2.5, 5.0):
            step = mantissa * 10.0 ** k
            first, last = np.floor(lo / step + 1e-9) * step, np.ceil(hi / step - 1e-9) * step
            if round((last - first) / step) <= nbins:
                set_lim(first, last)
                ticks = first + step * np.arange(round((last - first) / step) + 1)
                axis.set_major_locator(FixedLocator(np.round(ticks, 10)))
                return
    raise RuntimeError("no tick step found")


def trajectory_grid(profiles, x_hormone, y_hormone, x_title, y_title, stem, x_nbins=3, ytick_space=YTICK_SPACE):
    """One panel per rat: y_hormone against x_hormone from t = 0, coloured by time."""
    post = profiles[profiles.timepoint >= 0].sort_values(["animal_id", "timepoint"])
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    norm, cmap = Normalize(vmin=0.0, vmax=60.0), plt.get_cmap("viridis")
    cell_w = (PAGE_W - LEFT - CBAR_SPACE) / 3.0
    plot_w = cell_w - ytick_space
    plot_h = (PAGE_H - TOP - BOTTOM - 2 * (ROW_TITLE + XTICK_SPACE)) / 2.0

    axes = []
    for k, rat in enumerate(LZ + ZDF):
        row, col = divmod(k, 3)
        left = LEFT + col * cell_w + ytick_space
        top = PAGE_H - TOP - ROW_TITLE - row * (ROW_TITLE + plot_h + XTICK_SPACE)
        ax = fig.add_axes([left / PAGE_W, (top - plot_h) / PAGE_H, plot_w / PAGE_W, plot_h / PAGE_H])
        axes.append(ax)
        data = post[post.animal_id == rat]
        x, y = data[f"{x_hormone}_predicted_pM"].to_numpy(float), data[f"{y_hormone}_predicted_pM"].to_numpy(float)
        time = np.round(nominal_time(data.timepoint), 3)
        points = np.column_stack([x, y]).reshape(-1, 1, 2)
        lines = LineCollection(np.concatenate([points[:-1], points[1:]], axis=1), cmap=cmap, norm=norm,
                               linewidth=LINE_W, capstyle="round", joinstyle="round", zorder=2)
        lines.set_array((time[:-1] + time[1:]) / 2.0)
        ax.add_collection(lines)
        ax.scatter(x[0], y[0], s=190, marker="o", facecolor="white", edgecolor=INK, linewidth=2.4, zorder=5,
                   clip_on=False)
        ax.scatter(x[-1], y[-1], s=160, marker="s", facecolor=INK, edgecolor=INK, linewidth=1.0, zorder=5,
                   clip_on=False)
        set_round_axis(ax.xaxis, ax.set_xlim, x, x_nbins)
        set_round_axis(ax.yaxis, ax.set_ylim, y, 4)
        ax.set_title(TITLES[rat], fontsize=TITLE, pad=8, color=INK)
        for spine in ax.spines.values():
            spine.set_color(INK)
            spine.set_linewidth(SPINE_W)
        ax.tick_params(axis="both", which="major", labelsize=TICK, width=1.6, length=6.0, color=INK,
                       labelcolor=INK, pad=4)
        ax.grid(False)

    plots_left, plots_right = LEFT + ytick_space, LEFT + 3 * cell_w
    plots_bottom, plots_top = BOTTOM + XTICK_SPACE, PAGE_H - TOP - ROW_TITLE
    fig.text((plots_left + plots_right) / 2 / PAGE_W, (BOTTOM - 0.10) / PAGE_H, x_title, ha="center",
             va="top", fontsize=LABEL, color=INK)
    # y title just left of the left column's tick labels
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tick_left = min(ax.yaxis.get_tightbbox(renderer).x0 for ax in axes[::3])
    y_label = fig.text((tick_left - 0.10 * fig.dpi) / fig.bbox.width, (plots_bottom + plots_top) / 2 / PAGE_H,
                       y_title, rotation=90, ha="right", va="center", fontsize=LABEL, color=INK)
    # colour bar clear of the right column's last x tick label
    right_ticks = max(t.get_window_extent(renderer).x1 for ax in axes[2::3] for t in ax.get_xticklabels()
                      if t.get_text())
    cbar_left = max(PAGE_W - CBAR_SPACE + 0.30, (right_ticks + CBAR_GAP * fig.dpi) / fig.dpi)
    cbar_ax = fig.add_axes([cbar_left / PAGE_W, plots_bottom / PAGE_H, 0.24 / PAGE_W,
                            (plots_top - plots_bottom) / PAGE_H])
    mappable = ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    cbar = fig.colorbar(mappable, cax=cbar_ax)
    cbar.set_ticks([0, 15, 30, 45, 60])
    cbar.ax.tick_params(labelsize=CBAR_TICK, width=1.6, length=6.0)
    cbar.outline.set_linewidth(SPINE_W)
    cbar.set_label("Time after glucose (min)", fontsize=CBAR_LABEL, labelpad=10)

    handles = [Line2D([], [], ls="none", marker="o", markersize=13, markerfacecolor="white", markeredgecolor=INK,
                      markeredgewidth=2.4, label="Start (0 min)"),
               Line2D([], [], ls="none", marker="s", markersize=12, markerfacecolor=INK, markeredgecolor=INK,
                      label="Last sample (60 min)")]
    legend = fig.legend(handles=handles, loc="lower left", ncol=1, frameon=False, fontsize=LEGEND,
                        bbox_to_anchor=(y_label.get_window_extent(renderer).x0 / fig.bbox.width, 0.0),
                        handletextpad=0.4, labelspacing=0.35, borderaxespad=0.1, borderpad=0.0, handlelength=1.0)
    extra = fig.get_default_bbox_extra_artists() + [y_label, legend]
    save(fig, stem, bbox_inches="tight", pad_inches=0.06, bbox_extra_artists=extra, facecolor="white")


# ---- associations ----

RIGHT_OF_SYMBOL = (0.075, 0.0, "left", "center")


def associations():
    """C-peptide–glucagon, insulin–C-peptide and insulin–glucagon associations after the glucose injection.

    a, c, e  trajectory of each rat from t = 0 (open circle) to the last sample (black square), coloured by the time
             after the injection on the nominal clock (figure_style.nominal_time): C-peptide (x) against glucagon (y),
             insulin (x) against C-peptide (y) and insulin (x) against glucagon (y); axis ranges are set per rat, from
             one labelled tick to another
    b, d     Pearson r between the two profiles of each rat over the 24 samples from t = 0, with the group mean +/- SD;
             p: Student's t-test on Fisher z-transformed coefficients"""
    use_arial()
    profiles = pd.read_csv(PROFILES)
    trajectory_grid(profiles, "c_peptide", "glucagon", "[C-peptide] (pM)", "[Glucagon] (pM)",
                    "si_cpeptide_glucagon_trajectories", x_nbins=2)          # four-digit x ticks need room
    correlation_figure(correlations(profiles, "c_peptide", "glucagon", RATS), "C-peptide–glucagon correlation",
                       "si_cpeptide_glucagon_r", label_at={"Rat8": (-0.10, -0.018, "right", "top")})
    trajectory_grid(profiles, "insulin", "c_peptide", "[Insulin] (pM)", "[C-peptide] (pM)",
                    "si_insulin_cpeptide_trajectories", ytick_space=1.16)    # four-digit y ticks
    # the two middle rats sit on their group's error bar: labels to the right of the symbol
    correlation_figure(correlations(profiles, "insulin", "c_peptide", RATS), "Insulin–C-peptide correlation",
                       "si_insulin_cpeptide_r", label_at={"Rat2": RIGHT_OF_SYMBOL, "Rat8": RIGHT_OF_SYMBOL})
    trajectory_grid(profiles, "insulin", "glucagon", "[Insulin] (pM)", "[Glucagon] (pM)",
                    "si_insulin_glucagon_trajectories")


def main():
    for draw in (fasting_levels, device_vs_elisa, associations):
        with plt.rc_context():          # every figure starts from the default settings
            draw()


if __name__ == "__main__":
    main()
