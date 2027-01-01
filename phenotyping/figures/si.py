#!/usr/bin/env python3
"""SI figures of the sampling density (SI Section S21).

peak_captured     share of each LZ and ZDF rat's own C-peptide peak captured at each GTT design (unsmoothed profile)
                  (outputs/figures/si_peak_captured)
feature_recovery  number of features intact, degraded or lost at each design: a) GTT, the 180 features that vary on
                  the full record; b) fed state, the 160 candidate features, with the features that the new-zero rule
                  adds to the lost ones hatched (si_feature_recovery)

Every figure is written as .pdf and .png. The designs and states are defined in src/sampling_density.py.

Input   data/sampling_density/gtt_peak_share.csv, gtt_recovery.csv, fed_recovery.csv

    python figures/si.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import AutoMinorLocator

from fig4 import LZ, SAMPLING, ZDF, gtt_style, save

GTT_DESIGNS = ["full", "every2", "every3", "draws5", "draws4", "draws3"]
GTT_LABELS = ["2.7 min\n(24)", "~5 min\n(13)", "~8 min\n(9)", "~15 min\n(5 draws)", "0/15/30/60\n(4 draws)",
              "30 min\n(3 draws)"]
FED_INTERVALS = [2.5, 5.0, 7.5, 10.0, 15.0, 30.0]
FED_LABELS = ["2.5 min\n(13)", "5 min\n(7)", "7.5 min\n(5)", "10 min\n(4)", "0/15/30\n(3)", "0/30\n(2)"]
GTT_AXIS = "Sampling interval during the GTT (samples after the injection)"
SHADE = "#EDEDED"                        # the conventional blood-draw designs
INK = gtt_style.INK


# ---- C-peptide peak captured ----

def peak_captured():
    """One line per rat: % of its own full-record C-peptide peak captured by each GTT design."""
    table = pd.read_csv(SAMPLING / "gtt_peak_share.csv").set_index(["animal_id", "design"])
    shares = {rat: np.array([100 * float(table.loc[(rat, d), "c_peptide_peak_share"]) for d in GTT_DESIGNS])
              for rat in LZ + ZDF}
    if not all(np.isclose(shares[rat][0], 100) for rat in shares):
        raise ValueError("the full design must capture every peak")
    if not all(np.isclose(shares[rat][-1], 100) for rat in ZDF):
        raise ValueError("the ZDF label assumes that the three ZDF rats are at 100 % at the coarsest design")
    fig, ax = plt.subplots(figsize=(20.0, 9.6))
    xs = np.arange(len(GTT_DESIGNS))
    offsets = (-0.16, -0.10, -0.04, 0.04, 0.10, 0.16)
    lz_fill, zdf_fill = gtt_style.BAR_COLORS[0][1], gtt_style.BAR_COLORS[1][1]
    for k, rat in enumerate(LZ + ZDF):
        color = lz_fill if rat in LZ else zdf_fill
        ax.plot(xs + offsets[k], shares[rat], color=color, lw=3.0, alpha=0.9, zorder=2)
        ax.scatter(xs + offsets[k], shares[rat], s=300, marker=gtt_style.MARKERS[rat], facecolor=color,
                   edgecolor="white", linewidth=1.6, zorder=4)
    for k, rat in enumerate(LZ):                                 # labels at the coarsest design
        ax.annotate(f"LZ {gtt_style.RAT_LABELS[rat]}", (xs[-1] + offsets[k], shares[rat][-1]),
                    textcoords="offset points", xytext=(26, 0), ha="left", va="center",
                    fontsize=gtt_style.RAT_LABEL_SIZE, color=INK)
    ax.annotate("ZDF R1–R3", (xs[-1] + offsets[-1], 100), textcoords="offset points", xytext=(26, 0), ha="left",
                va="center", fontsize=gtt_style.RAT_LABEL_SIZE, color=INK)
    first = GTT_DESIGNS.index("draws5")
    ax.axvspan(first - 0.5, len(GTT_DESIGNS) - 0.5, color=SHADE, zorder=0, lw=0)
    ax.text((first + len(GTT_DESIGNS) - 1) / 2, 6, "conventional blood draws", ha="center", va="bottom",
            fontsize=gtt_style.RAT_LABEL_SIZE, color="#555555")
    ax.set_xlim(-0.45, len(GTT_DESIGNS) - 0.1)
    ax.set_ylim(0, 108)
    ax.set_xticks(xs, labels=GTT_LABELS)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_ylabel("C-peptide peak captured\n(% of the full-record peak)", labelpad=14)
    ax.set_xlabel(GTT_AXIS, labelpad=16)
    gtt_style.style_axis(ax)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, "si_peak_captured", pdf_dpi="figure", bbox_inches="tight", facecolor="white")
    for rat in LZ + ZDF:
        print(f"    {rat}: " + ", ".join(f"{v:.0f}%" for v in shares[rat]))


# ---- features intact, degraded or lost ----

# light to dark = lost to intact, in the taupe of Fig. 4j
COLORS = {"intact": "#7A6052", "degraded": "#B9A291", "lost": "#E9DED6"}
OUTLINE = "#8C7365"
TEXT_ON = {"intact": "white", "degraded": INK, "lost": INK}
MIN_INSIDE = 0.075                      # segments shorter than this share of the y range get their number outside


def gtt_counts():
    table = pd.read_csv(SAMPLING / "gtt_recovery.csv")
    rows = []
    for design in GTT_DESIGNS:
        n = table[table.design == design].state.value_counts()
        n = {s: int(n.get(s, 0)) for s in ("intact", "degraded", "lost", "constant on the full record")}
        if n["intact"] + n["degraded"] + n["lost"] != 180 or n["constant on the full record"] != 1:
            raise ValueError(f"unexpected GTT counts at {design}: {n}")
        rows.append(dict(design=design, intact=n["intact"], degraded=n["degraded"], zero_rule=0, lost=n["lost"]))
    return rows


def fed_counts():
    table = pd.read_csv(SAMPLING / "fed_recovery.csv")
    rows = []
    for interval in FED_INTERVALS:
        d = table[table.interval_min == interval]
        rule, base = d.state.value_counts(), d.state_without_new_zero_rule.value_counts()
        rule, base = ({s: int(n.get(s, 0)) for s in ("intact", "degraded", "lost")} for n in (rule, base))
        if (len(d) != 160 or base["intact"] != rule["intact"]
                or not base["degraded"] - rule["degraded"] == rule["lost"] - base["lost"] >= 0):
            raise ValueError(f"unexpected fed counts every {interval} min")
        rows.append(dict(design=interval, intact=base["intact"], degraded=rule["degraded"],
                         zero_rule=rule["lost"] - base["lost"], lost=base["lost"]))
    return rows


def recovery_bars(ax, rows, labels, n, conventional_from, xlabel, ylabel):
    xs = np.arange(len(rows))
    ymax = n * 1.20
    ax.axvspan(conventional_from - 0.5, len(rows) - 0.5, color=SHADE, zorder=0, lw=0)
    ax.text((conventional_from + len(rows) - 1) / 2, n * 1.155, "conventional blood draws", ha="center",
            va="center", fontsize=gtt_style.RAT_LABEL_SIZE, color="#555555")
    width = 0.62
    for x, r in zip(xs, rows):
        bottom = 0
        segments = [("intact", r["intact"], None), ("degraded", r["degraded"], None),
                    ("degraded", r["zero_rule"], "///"), ("lost", r["lost"], None)]
        for state, h, hatch in segments:
            if h == 0:
                continue
            ax.add_patch(Rectangle((x - width / 2, bottom), width, h, facecolor=COLORS[state], edgecolor="white",
                                   lw=2.0, zorder=2))
            if hatch:
                ax.add_patch(Rectangle((x - width / 2, bottom), width, h, facecolor="none",
                                       edgecolor=COLORS["intact"], hatch=hatch, lw=0, zorder=3))
            if h / ymax >= MIN_INSIDE:
                ax.text(x, bottom + h / 2, str(h), ha="center", va="center", fontsize=gtt_style.P_SIZE, zorder=5,
                        color=TEXT_ON[state],
                        bbox=dict(boxstyle="round,pad=0.15", facecolor=COLORS[state], edgecolor="none") if hatch
                        else None)
            elif state == "lost":                                # small lost segment: number above the bar
                ax.text(x, n + n * 0.012, str(h), ha="center", va="bottom", fontsize=gtt_style.P_SIZE, color=INK,
                        zorder=5)
            else:
                raise ValueError(f"no room for the {state} count {h} at {r['design']}")
            bottom += h
        ax.add_patch(Rectangle((x - width / 2, 0), width, n, facecolor="none", edgecolor=OUTLINE, lw=1.6, zorder=4))
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0, ymax)
    ax.set_xticks(xs, labels=labels)
    ax.set_yticks(np.arange(0, n + 1, 40 if n == 160 else 30))
    ax.set_ylabel(ylabel, labelpad=14)
    ax.set_xlabel(xlabel, labelpad=16)
    gtt_style.style_axis(ax)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def feature_recovery():
    """Stacked bars of the features intact (CCC >= 0.90 and normalized RMSE <= 0.20 against the full record),
    degraded and lost (not defined or newly constant) at each design."""
    gtt, fed = gtt_counts(), fed_counts()
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(20.0, 18.4), gridspec_kw=dict(hspace=0.62))
    recovery_bars(ax_a, gtt, GTT_LABELS, 180, GTT_DESIGNS.index("draws5"), GTT_AXIS,
                  "GTT features\n(of 180, nine rats)")
    recovery_bars(ax_b, fed, FED_LABELS, 160, FED_INTERVALS.index(15.0),
                  "Sampling interval in the fed state (samples in 30 minutes)", "Fed-state features\n(of 160, nine rats)")
    handles = [Patch(facecolor=COLORS[s], edgecolor=OUTLINE, lw=1.2, label=s) for s in ("intact", "degraded", "lost")]
    ax_a.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False,
                fontsize=gtt_style.RAT_LABEL_SIZE, handlelength=1.2, handleheight=0.9, columnspacing=1.4,
                borderaxespad=0)
    zero = Patch(facecolor=COLORS["degraded"], edgecolor=COLORS["intact"], hatch="///", lw=0,
                 label="degraded; lost if a new zero in a rat counts as lost")
    ax_b.legend(handles=handles + [zero], loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=4, frameon=False,
                fontsize=gtt_style.RAT_LABEL_SIZE, handlelength=1.2, handleheight=0.9, columnspacing=1.4,
                borderaxespad=0)
    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        ax.text(-0.115, 1.10, letter, transform=ax.transAxes, fontsize=gtt_style.LABEL_SIZE * 1.15,
                fontweight="bold", ha="left", va="bottom", color=INK)
    save(fig, "si_feature_recovery", pdf_dpi="figure", bbox_inches="tight", facecolor="white")
    for name, rows in (("GTT", gtt), ("fed", fed)):
        for r in rows:
            print(f"    {name} {str(r['design']):7s} intact {r['intact']:3d}  degraded {r['degraded']:3d}"
                  f" (+{r['zero_rule']:2d} new zero)  lost {r['lost']:3d}")


def main():
    for draw in (peak_captured, feature_recovery):
        with plt.rc_context():          # every figure starts from the default settings
            gtt_style.use_arial()
            draw()


if __name__ == "__main__":
    main()
