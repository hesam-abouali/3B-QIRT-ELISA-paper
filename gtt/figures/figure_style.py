"""Shared inputs, typography, nominal time axis, bar panels and saving of the GTT figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "figures"
LZ = ["Rat1", "Rat2", "Rat3"]
ZDF = ["Rat7", "Rat8", "Rat9"]
RATS = LZ + ZDF
PROFILES = ROOT / "data" / "concentrations" / "concentration_timeseries.csv"
RAW = ROOT / "data" / "raw" / "gtt_post_injection.csv"
MARKERS = dict(zip(RATS, ["o", "s", "^", "D", "v", "X"]))
RAT_LABELS = {rat: f"R{i % 3 + 1}" for i, rat in enumerate(RATS)}
RECORDED_ANCHORS_MIN = np.array([0.0, 16.0, 29.333, 45.333, 61.333])
NOMINAL_ANCHORS_MIN = np.array([0.0, 15.0, 30.0, 45.0, 60.0])
# the blood-sampling times to five decimals, as some of the paper's figures used them (the nominal-clock positions
# of the device samples differ by less than 0.001 min)
RECORDED_ANCHORS_5DP = np.array([0.0, 16.0, 29.33333, 45.33333, 61.33333])
# heatmap and table panels, in the style of the fed-state selection heatmap
FONT_SIZE = 28
BORDER = 2.8
ROW_HEIGHT = (8.509 - 1.672) / 12      # inches


def use_arial():
    plt.rcParams.update({
        "font.family": "Arial",
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "axes.titleweight": "normal",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
    })


def nominal_time(values, recorded=RECORDED_ANCHORS_MIN):
    """Times on the nominal clock: the blood-sampling times (0, 16, 29.3, 45.3 and 61.3 min after the
    injection) are plotted at 0, 15, 30, 45 and 60 min and the device samples between them by linear
    interpolation; pre-injection times are unchanged."""
    t = np.asarray(values, dtype=float)
    mapped = np.where(t < 0.0, t, np.interp(t, recorded, NOMINAL_ANCHORS_MIN))
    for anchor, nominal in zip(recorded, NOMINAL_ANCHORS_MIN):
        mapped = np.where(np.isclose(t, anchor, atol=5e-4), nominal, mapped)
    return np.round(mapped, 6)


def style_table_axis(ax):
    """Heatmap and table panels: black borders, Arial labels of FONT_SIZE, no grid or minor ticks."""
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(BORDER)
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE, length=4, width=BORDER, color="black",
                   labelcolor="black")
    for text in [ax.xaxis.label, ax.yaxis.label, ax.title, *ax.get_xticklabels(), *ax.get_yticklabels()]:
        text.set_fontfamily("Arial")
        text.set_fontsize(FONT_SIZE)
        text.set_fontweight("normal")
    ax.xaxis.labelpad = ax.yaxis.labelpad = 10
    ax.minorticks_off()
    ax.grid(False)


def label_margin(labels):
    """Width (inches) of the longest row label of a heatmap or table panel, plus a gap."""
    font = FontProperties(family="Arial", size=FONT_SIZE)
    return max(TextPath((0, 0), text, prop=font).get_extents().width / 72 for text in labels) + 0.28


# ---- bar panels: group mean +/- SD with the value of each rat ----

BAR_COLORS = ((0, "#607D8B", "#40545E"), (1, "#8A4F4A", "#633834"))   # (x, fill, edge): LZ, ZDF
INK, REFERENCE = "#111111", "#888888"
LABEL_SIZE, TICK_SIZE, RAT_LABEL_SIZE, P_SIZE = 35.578125, 33.0, 28.25, 28.5


def p_label(p):
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.2f}" if p >= 0.1 else f"p = {p:.3f}"


def label_offsets(ys, top):
    """Label placement of the three rats of a bar (offset in points, ha, va), in left-centre-right order:
    highest above, lowest below, middle to a side; all three above when they are close together."""
    ny = [y / top for y in ys]
    specs = [None, None, None]
    if max(ny) - min(ny) < 0.13:
        return [(off, "center", "bottom") for off in ((-22, 20), (0, 30), (22, 20))]
    low, mid, high = sorted(range(3), key=lambda i: ny[i])
    specs[high] = ((34, 12), "left", "bottom") if high == 1 else ((0, 20), "center", "bottom")
    if ny[low] < 0.11:
        specs[low] = ((-26, 3), "right", "center") if low == 0 else ((26, 3), "left", "center")
    elif low == 1:
        specs[low] = ((34, -12), "left", "top")
    else:
        specs[low] = ((0, -20), "center", "top")
    specs[mid] = ((-26, 0), "right", "center") if mid == 0 else ((26, 4 if mid == 1 else 0), "left", "center")
    return specs


def style_axis(ax):
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(2.4)
    ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE, width=1.6, length=7.0, color=INK, labelcolor=INK)
    ax.tick_params(axis="both", which="minor", width=1.2, length=4.0, color=INK)
    ax.xaxis.label.set_size(LABEL_SIZE)
    ax.yaxis.label.set_size(LABEL_SIZE)


def bars(ax, values):
    """Group mean +/- SD bars; returns the LZ and ZDF values."""
    groups = values.loc[LZ].to_numpy(float), values.loc[ZDF].to_numpy(float)
    for (x, color, edge), group in zip(BAR_COLORS, groups):
        ax.bar(x, group.mean(), width=0.58, color=color, alpha=0.34, edgecolor=edge, linewidth=3.0, zorder=2)
        ax.errorbar(x, group.mean(), yerr=group.std(ddof=1), fmt="none", ecolor=INK, elinewidth=2.2, capsize=8.0,
                    capthick=2.2, zorder=3)
    return groups


def bracket(ax, y, drop, text_y, p):
    ax.plot([0, 0, 1, 1], [y - drop, y, y, y - drop], color=INK, lw=2.0, clip_on=False, zorder=7)
    ax.text(0.5, text_y, p_label(p), ha="center", va="bottom", fontsize=P_SIZE, color=INK)


def save(fig, stem, png_dpi=600, pdf_dpi="figure", **options):
    """Write outputs/figures/<stem>.pdf and .png (pdf_dpi sets the resolution of rasterized parts, such as
    colour bars, in the PDF)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, dpi in ((OUT_DIR / f"{stem}.pdf", pdf_dpi), (OUT_DIR / f"{stem}.png", png_dpi)):
        fig.savefig(path, dpi=dpi, **options)
        print(f"  Saved: {path}")
    plt.close(fig)
