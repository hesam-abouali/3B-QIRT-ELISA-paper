#!/usr/bin/env python3
"""Fig. 4: fed-state and GTT features of the metabolic phenotypes.

a    six top-ranked fed-state features: z-scores, phenotype mean +/- SD, Hedges' g of the three phenotype pairs
     (outputs/figures/fig4_a)
b    share of each held-out rat's fold-specific |SHAP| in three measurement groups (fig4_b)
c–g  HOMA-IR, QUICKI, adapted Matsuda index, C-peptide disposition index DI^C,AUC_30 and insulin–glucagon r of the
     LZ and ZDF rats, device values; p, two-sided Student's t (fig4_c_to_g)
h    the six GTT features selected most often by the 28 perfect combinations: z-scores and Hedges' g (fig4_h)
i    volcano plots of every candidate feature: fed-state phenotype pairs and GTT, with Benjamini–Hochberg counts
     (fig4_i)
j    sampling designs at which the group differences of the features of a and h are kept (fig4_j)
k    hormone family and feature type of the selected GTT and fed-state features (fig4_k)

Every panel is written as .pdf and .png; the panels are placed together by hand. Line widths and type sizes are
chosen so that the panels print alike at the sizes at which they are placed (PLACED_SCALE). The layout checks measure
the text in Arial, so the script stops if Arial is not installed.

Input   fed_state/data/features/fedstate_X.csv, fedstate_meta.csv; fed_state/data/shap/shap_values.csv;
        fed_state/data/classification/selected_features.csv
        gtt/data/concentrations/concentration_timeseries.csv, gtt/data/raw/gtt_post_injection.csv,
        gtt/data/features/gtt_X.csv, gtt_meta.csv; gtt/data/classification/scores_by_assignment.csv,
        selected_features_true_labels.csv
        data/feature_families_and_types.csv, data/sampling_density/gtt_separation.csv, fed_separation.csv

    python figures/fig4.py
"""
import sys
import textwrap
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GTT = ROOT.parent / "gtt"
FED = ROOT.parent / "fed_state"
sys.path[:0] = [str(GTT / "figures"), str(GTT / "src")]

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.font_manager import FontProperties, findfont  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402
from scipy import stats  # noqa: E402

import figure_style as gtt_style  # noqa: E402  (GTT figures: bar panels, rat markers and labels)
from indices import clinical_indices  # noqa: E402
from summarize import merged_recurrence  # noqa: E402

OUT_DIR = ROOT / "outputs" / "figures"
MAP = ROOT / "data" / "feature_families_and_types.csv"
SAMPLING = ROOT / "data" / "sampling_density"
FED_FEATURES = FED / "data" / "features"
GTT_FEATURES = GTT / "data" / "features"
GTT_CLASSIFICATION = GTT / "data" / "classification"
LZ, ZDF = gtt_style.LZ, gtt_style.ZDF
TEXT_COLOR, HEDGES_COLOR = "#1f2933", "#3F3F3F"

# printed size / source size of each panel in the assembled figure (source frame or width in points; placed size in
# 1/600 in): line widths of the other panels are set so that they print as panel a's
UNIT_PT = 72.0 / 600.0
PLACED_SCALE = {"a": 1577 * UNIT_PT / 550.297, "bars": 5003 * UNIT_PT / 2459.46, "shap": 1857 * UNIT_PT / 723.763,
                "tables": 1941 * UNIT_PT / 666.54}
PANEL_A_LINES = {"spine": 2.7, "tick_w": 1.62, "tick_len": 7.0, "bar_edge": 1.8, "error": 1.8 * 1.40 * 1.20 * 1.20,
                 "capsize": 3.5}

# type sizes of panels a, h and i (points)
ANNOTATION_SIZE = 13.0 * 1.40 * 0.80 * 0.60 * 1.35 * 1.35 * 1.15     # 18.3
X_TICK_SIZE = 21.0 * 1.40 * 1.40 * 0.60                               # 24.7
Y_TICK_SIZE = 17.85 * 1.40 * 1.40 * 0.60 * 1.20                       # 25.2
TITLE_SIZE = 18.0 * 1.40 * 1.40 * 0.60                                # 21.2
Y_LABEL_SIZE = 25.875 * 1.40 * 1.40 * 0.60                            # 30.4
POINT_SIZE = 58 * 1.40 * 1.20 * 1.20

# measurement groups of panel b (SI Table S9); their colours head panels a and h
GROUP_COLORS = {"A": "#648F7B", "B": "#66629C", "C": "#FDC57E"}
GROUP_NAMES = {"A": "Reference glucose", "B": "Hormone levels", "C": "Hormone dynamics"}
SHAP_GROUP = {
    "glucose_avg_mM": "A",
    "c_peptide_glucose_efficiency": "B",
    "glucagon_glucose_efficiency": "B",
    "glucagon_glucose_corrected_5p6": "B",
    "insulin_glucose_corrected_5p6": "B",
    "glucagon_auc_glucose_corrected": "B",
    "glucagon_auc_glucose_efficiency": "B",
    "beta_cell_insulin_cpeptide_correlation": "C",
    "corr_insulin_c_peptide": "C",
    "corr_c_peptide_glucagon_significant": "C",
    "insulin_glucose_correlation_pvalue": "C",
    "c_peptide_osc_frequency": "C",
    "c_peptide_osc_signal_entropy": "C",
    "c_peptide_osc_zero_crossings": "C",
    "c_peptide_rate_max_decrease": "C",
    "c_peptide_auc_above_baseline": "C",
    "glucagon_kinetics_peak_count": "C",
    "glucagon_peak_total_excursion": "C",
    "insulin_peak_total_excursion": "C",
    "insulin_glucose_peak_efficiency": "C",
}

# panel headers (a and h): a light band (12 % of the group colour) with an axis tag (55 %) on the left
HEADER_HEIGHT, HEADER_GAP = 0.72, 0.045                               # inches
TAG_WIDTH, TAG_MARGIN = 1.02, 0.08                                    # inches
TAG_SIZE = 7.0 / PLACED_SCALE["a"]                                    # 7 pt printed
TAG_INK = "#333333"


def blend(color, mix):
    """`mix` of the colour, the rest white."""
    return tuple(mix * c + (1 - mix) for c in to_rgb(color))


def lines(panel):
    """Line widths (pt) for a panel that print as panel a's."""
    factor = PLACED_SCALE["a"] / PLACED_SCALE[panel]
    return {key: value * factor for key, value in PANEL_A_LINES.items()}


def text_width(text, size, style="normal"):
    """Width in inches of the widest line of a text in Arial."""
    font = FontProperties(family="Arial", size=size, style=style)
    return max(TextPath((0, 0), line, prop=font).get_extents().width for line in text.split("\n")) / 72


def hedges_g(a, b):
    """Hedges' g of b minus a, with the pooled SD."""
    n_a, n_b = len(a), len(b)
    df = n_a + n_b - 2
    pooled = ((n_a - 1) * float(np.std(a, ddof=1)) ** 2 + (n_b - 1) * float(np.std(b, ddof=1)) ** 2) / df
    return float((1 - (3 / (4 * df - 1))) * float(np.mean(b) - np.mean(a)) / np.sqrt(pooled))


def header(fig, x0, bottom, width, height, tag_x, name_x, axis, title, title_size, color):
    """Header of a panel (figure coordinates): band from x0, tag of TAG_WIDTH with the axis name centred at tag_x, and
    the title centred at name_x."""
    figure_width = fig.get_size_inches()[0]
    fig.add_artist(Rectangle((x0, bottom), width, height, transform=fig.transFigure, facecolor=blend(color, 0.12),
                             edgecolor="none", clip_on=False))
    fig.add_artist(Rectangle((x0, bottom), TAG_WIDTH / figure_width, height, transform=fig.transFigure,
                             facecolor=blend(color, 0.55), edgecolor="none", clip_on=False))
    tag = fig.text(tag_x, bottom + height / 2, axis, ha="center", va="center", fontfamily="Arial", fontsize=TAG_SIZE,
                   fontweight="bold", color=TAG_INK)
    name = fig.text(name_x, bottom + height / 2, title, ha="center", va="center", multialignment="center",
                    fontfamily="Arial", fontsize=title_size, fontweight="normal", color="black")
    renderer = fig.canvas.get_renderer()
    band_width = width * figure_width - TAG_WIDTH
    if (tag.get_window_extent(renderer).width / fig.dpi > TAG_WIDTH - 2 * TAG_MARGIN
            or name.get_window_extent(renderer).width / fig.dpi > band_width - 2 * TAG_MARGIN
            or name.get_window_extent(renderer).height / fig.dpi > HEADER_HEIGHT):
        raise ValueError(f"header text does not fit: {title!r}")


def save(fig, stem, pdf_dpi=300, png_dpi=300, page=None, **options):
    """Write outputs/figures/<stem>.pdf and .png; page(dpi), if given, returns the page of each file."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, dpi in ((OUT_DIR / f"{stem}.pdf", pdf_dpi), (OUT_DIR / f"{stem}.png", png_dpi)):
        if page:
            options["bbox_inches"] = page(dpi)
        fig.savefig(path, dpi=dpi, **options)
    plt.close(fig)
    print(f"  {OUT_DIR / stem}.pdf and .png")


# ---- a: six top-ranked fed-state features ----

PHENOTYPES = ["healthy", "pre-diabetic", "diabetic"]
PHENOTYPE_LABELS = {"healthy": "LZ", "pre-diabetic": "OZ", "diabetic": "ZDF"}
PHENOTYPE_COLORS = {"healthy": "#607D8B", "pre-diabetic": "#A88962", "diabetic": "#8A4F4A"}
PAIRS = [("healthy", "pre-diabetic"), ("healthy", "diabetic"), ("pre-diabetic", "diabetic")]
# feature, title, physiological axis (header colour: the measurement group of the axis)
FED_PANELS = [
    ("glucose_avg_mM", "Glucose avg mM", "Axis 1"),
    ("beta_cell_insulin_cpeptide_correlation", "β-cell insulin/C-peptide coupling", "Axis 2"),
    ("c_peptide_glucose_efficiency", "C-peptide–glucose efficiency", "Axis 2"),
    ("glucagon_auc_glucose_corrected", "Glucose-corrected glucagon AUC", "Axis 2"),
    ("c_peptide_osc_frequency", "C-peptide oscillation frequency", "Axis 3"),
    # the Shannon-entropy formula applied to the histogram of the C-peptide profile; its values fall as the
    # C-peptide range rises
    ("c_peptide_osc_signal_entropy", "Inverse C-peptide fluctuation amplitude", "Axis 3"),
]
AXIS_GROUP = {"Axis 1": "A", "Axis 2": "B", "Axis 3": "C"}
COUPLING = "beta_cell_insulin_cpeptide_correlation"     # hormone dynamics (C) in Table S9, shown with Axis 2 (B)
TOP_ANNOTATION = {"glucose_avg_mM", "c_peptide_osc_signal_entropy"}  # Hedges' g at the top of these panels
Z_BORDER = 1.8 * 1.5


def panel_a():
    """Phenotype mean +/- SD of the z-scored values (nine rats, SD with ddof 0) of six features of the two reported
    fed-state recipes, the value of each rat, and Hedges' g of the three phenotype pairs."""
    for feature, _, axis in FED_PANELS:
        if SHAP_GROUP[feature] != AXIS_GROUP[axis] and feature != COUPLING:
            raise ValueError(f"{feature}: header colour is not its measurement group")
    x_df = pd.read_csv(FED_FEATURES / "fedstate_X.csv")
    meta = pd.read_csv(FED_FEATURES / "fedstate_meta.csv")
    order = meta.assign(
        phenotype_order=meta["rat_type"].map({label: i for i, label in enumerate(PHENOTYPES)}),
        rat_number=meta["animal_id"].str.replace("Rat", "", regex=False).astype(int),
    ).sort_values(["phenotype_order", "rat_number"]).index
    phenotype = meta.loc[order, "rat_type"].to_numpy()
    values = x_df.loc[order, [feature for feature, _, _ in FED_PANELS]].astype(float).reset_index(drop=True)
    z_values = ((values - values.mean(axis=0)) / values.std(axis=0, ddof=0)).fillna(0.0)

    extremes = []
    for feature, _, _ in FED_PANELS:
        extremes.extend(np.abs(z_values[feature]).tolist())
        for group in PHENOTYPES:
            group_values = z_values[feature].to_numpy()[phenotype == group]
            mean, sd = float(np.mean(group_values)), float(np.std(group_values, ddof=1))
            extremes.extend([abs(mean - sd), abs(mean + sd)])
    y_lim = max(2.0, np.ceil(max(extremes) * 2) / 2 + 0.25)

    plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial"], "pdf.fonttype": 42, "ps.fonttype": 42,
                         "font.weight": "normal", "axes.titleweight": "normal", "axes.labelweight": "normal",
                         "figure.dpi": 150, "savefig.dpi": 600})
    fig, axes = plt.subplots(2, 3, figsize=(15.28299756097561, 8.8), sharex=True, sharey=True)
    axes = axes.ravel()
    x = np.arange(len(PHENOTYPES))
    for index, (ax, (feature, title, _)) in enumerate(zip(axes, FED_PANELS)):
        groups = [z_values[feature].to_numpy()[phenotype == group] for group in PHENOTYPES]
        error_width = PANEL_A_LINES["error"]
        ax.bar(x, [float(np.mean(g)) for g in groups], yerr=[float(np.std(g, ddof=1)) for g in groups],
               color=[PHENOTYPE_COLORS[group] for group in PHENOTYPES], edgecolor="black", linewidth=1.8,
               alpha=0.38, width=0.62, capsize=3.5,
               error_kw={"elinewidth": error_width, "capthick": error_width, "ecolor": "black", "zorder": 4},
               zorder=2)
        for i, (group, group_values) in enumerate(zip(PHENOTYPES, groups)):
            ax.scatter(i + np.array([-0.12, 0.0, 0.12])[:len(group_values)], group_values, s=POINT_SIZE,
                       color=PHENOTYPE_COLORS[group], edgecolor="black", linewidth=1.0, zorder=3)
        g_lines = []
        for a, b in PAIRS:
            g = hedges_g(groups[PHENOTYPES.index(a)], groups[PHENOTYPES.index(b)])
            g_lines.append(f"g({PHENOTYPE_LABELS[b]}-{PHENOTYPE_LABELS[a]})={g:+.2f}")
        top = feature in TOP_ANNOTATION
        ax.text(0.40 if top else 0.50, 0.93 if top else 0.07, "\n".join(g_lines), transform=ax.transAxes,
                ha="center", va="top" if top else "bottom", fontsize=ANNOTATION_SIZE, color=HEDGES_COLOR)
        ax.axhline(0, color="black", linewidth=1.8, zorder=1)
        ax.set_ylim(-y_lim, y_lim)
        ax.set_yticks([-2, -1, 0, 1, 2])
        ax.set_xticks(x)
        ax.set_title("\n".join(textwrap.wrap(title, width=24, break_long_words=False)), fontsize=TITLE_SIZE, pad=10)
        tick_width = max(1.0, Z_BORDER * 0.6)
        ax.tick_params(axis="x", length=7.0, width=tick_width, direction="out", bottom=True, top=False,
                       labelbottom=False, labelsize=X_TICK_SIZE, colors=TEXT_COLOR)
        ax.tick_params(axis="y", length=7.0, width=tick_width, direction="out", left=True, right=False,
                       labelsize=Y_TICK_SIZE, colors=TEXT_COLOR, labelleft=index % 3 == 0)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(Z_BORDER)
    for ax in axes[:3]:
        ax.set_xticks(x)
        ax.tick_params(axis="x", labelbottom=False, bottom=True)
    for ax in axes[-3:]:
        ax.set_xticks(x)
        ax.set_xticklabels([PHENOTYPE_LABELS[group] for group in PHENOTYPES], rotation=0, ha="center",
                           fontsize=X_TICK_SIZE)
        ax.tick_params(axis="x", labelbottom=True)
    fig.text(0.025, 0.54, "Feature z-score", rotation=90, ha="center", va="center", fontsize=Y_LABEL_SIZE,
             color=TEXT_COLOR)
    fig.subplots_adjust(left=0.0957272939528368, right=0.98488516411271, top=0.88, bottom=0.19, wspace=0.126,
                        hspace=0.62)
    figure_width, figure_height = fig.get_size_inches()
    tag_width = TAG_WIDTH / figure_width
    for ax, (_, _, axis) in zip(axes, FED_PANELS):        # headers replace the titles
        title, title_size = ax.get_title(), ax.title.get_fontsize()
        ax.set_title("")
        frame = ax.get_position()
        header(fig, frame.x0, frame.y1 + HEADER_GAP / figure_height, frame.width, HEADER_HEIGHT / figure_height,
               frame.x0 + tag_width / 2, frame.x0 + tag_width + (frame.width - tag_width) / 2, axis, title,
               title_size, GROUP_COLORS[AXIS_GROUP[axis]])
    save(fig, "fig4_a", pdf_dpi=600, bbox_inches="tight")


# ---- b: SHAP shares of the measurement groups ----

GROUPS = ["A", "B", "C"]
SHARE_TINT = {g: blend(color, 0.55) for g, color in GROUP_COLORS.items()}    # the tag colour of the headers
TITLE_COLORS = {"healthy": "#587b8d", "pre-diabetic": "#b48a55", "diabetic": "#a35b52"}
SHARE_TEXT, SHARE_TICK, SHARE_LABEL = 22.7, 24.7, 30.4        # values and legend, ticks, axis label (pt)
SHARE_LEGEND = {"handlelength": 1.0, "columnspacing": 0.6, "handletextpad": 0.4}


def shap_shares():
    """Share (%) of each held-out rat's absolute true-class SHAP values in each measurement group, in fold order."""
    shap = pd.read_csv(FED / "data" / "shap" / "shap_values.csv")
    true = shap[shap["class"] == shap["true_label"]].copy()
    missing = sorted(set(true["feature"]) - set(SHAP_GROUP))
    if missing:
        raise ValueError(f"features without a measurement group: {missing}")
    true["group"] = true["feature"].map(SHAP_GROUP)
    true["abs"] = true["shap_value"].abs()
    per_rat = true.pivot_table(index="animal_id", columns="group", values="abs", aggfunc="sum").reindex(columns=GROUPS)
    per_rat = per_rat.fillna(0)
    shares = per_rat.div(per_rat.sum(axis=1), axis=0) * 100
    info = true.groupby("animal_id")[["true_label", "pred_label", "fold"]].first()
    return shares.join(info).sort_values("fold")


def round_to_100(values):
    """Rounded to 0.1 by largest remainders, so the shares add up to exactly 100.0."""
    tenths = [v * 10 for v in values]
    floors = [int(t) for t in tenths]
    order = sorted(range(len(values)), key=lambda i: tenths[i] - floors[i], reverse=True)
    for i in order[: round(sum(tenths)) - sum(floors)]:
        floors[i] += 1
    return [f / 10 for f in floors]


def text_on(fill):
    """Ink on light fills, white on dark fills (relative luminance < 0.22)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(fill)]
    return "white" if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] < 0.22 else TEXT_COLOR


def panel_b():
    """100 % stacked bar of each held-out rat's SHAP group shares (shares of 3 % or more printed; * misclassified);
    the plot ends at the right end of the legend."""
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42})
    shares = shap_shares()
    fig, ax = plt.subplots(figsize=(10.0, 8.6))
    y, ticks, labels, colors = 0.0, [], [], []
    for phenotype in PHENOTYPES:
        for k, (_, r) in enumerate(shares[shares["true_label"] == phenotype].iterrows(), start=1):
            shown = round_to_100([r[g] for g in GROUPS])
            left = 0.0
            for g, label_value in zip(GROUPS, shown):
                value = float(r[g])
                ax.barh(y, value, left=left, height=0.72, color=SHARE_TINT[g], edgecolor="white", linewidth=3,
                        zorder=2)
                if value >= 3:
                    ax.text(left + value / 2, y, f"{int(label_value + 0.5)}", ha="center", va="center",
                            fontsize=SHARE_TEXT, color=text_on(SHARE_TINT[g]), zorder=3)
                left += value
            star = "*" if r["pred_label"] != r["true_label"] else ""
            ticks.append(y)
            labels.append(f"{PHENOTYPE_LABELS[phenotype]} R{k}{star}")
            colors.append(TITLE_COLORS[phenotype])
            y += 1.0
        y += 0.55
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_ylim(y - 0.55 + 0.1 - 0.5, -0.6)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Share of |SHAP| (%)", fontsize=SHARE_LABEL, color=TEXT_COLOR)
    w = lines("shap")
    ax.tick_params(axis="both", labelsize=SHARE_TICK, width=w["tick_w"], length=w["tick_len"], colors=TEXT_COLOR)
    ax.tick_params(axis="y", length=0, pad=10)
    for tick, color in zip(ax.get_yticklabels(), colors):
        tick.set_color(color)
    for spine in ax.spines.values():
        spine.set_linewidth(w["spine"])
        spine.set_color("black")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=SHARE_TINT[g], edgecolor="none") for g in GROUPS]
    names = [GROUP_NAMES[g] for g in GROUPS]
    legend = ax.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False,
                       fontsize=SHARE_TEXT, **SHARE_LEGEND)
    fig.tight_layout()
    # keep the legend where it is and extend the plot to the right end of its last label
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    box = legend.get_window_extent(renderer).transformed(to_figure)
    label_right = legend.get_texts()[-1].get_window_extent(renderer).transformed(to_figure).x1
    position = ax.get_position()
    legend.remove()
    fig.legend(handles, names, loc="lower left", bbox_to_anchor=(box.x0, box.y0), bbox_transform=fig.transFigure,
               borderaxespad=0, ncol=3, frameon=False, fontsize=SHARE_TEXT, **SHARE_LEGEND)
    ax.set_position([position.x0, position.y0, label_right - position.x0, position.height])
    save(fig, "fig4_b", facecolor="white", bbox_inches="tight")


# ---- c–g: GTT indices ----

# column, y label, x label, test scale (log: HOMA-IR, Matsuda, DI; untransformed: QUICKI; Fisher z: r)
MEASURES = [("homa_ir", "HOMA-IR", "Insulin resistance (fasting)", "log"),
            ("quicki", "QUICKI", "Insulin sensitivity (fasting)", "raw"),
            ("matsuda", "Matsuda index (adapted)", "Insulin sensitivity (dynamic)", "log"),
            ("di_auc30", "Disposition index,\nDI$^{C,\\mathrm{AUC}}_{30}$ (×10$^{3}$)", "β-cell function (0–30 min)",
             "log"),
            ("insulin_glucagon_r", "Insulin–glucagon r", "Coupling during the GTT", "fisher_z")]
DI_SHORT_LABEL = "DI$^{C,\\mathrm{AUC}}_{30}$ (×10$^{3}$)"    # one-line label; the panels after it keep its gap
LABEL_OVERRIDE = {("di_auc30", "Rat8"): ((24, 0), "left", "center"),
                  ("insulin_glucagon_r", "Rat2"): ((0, -22), "center", "top"),
                  ("matsuda", "Rat8"): ((-26, 0), "right", "center")}


def index_table():
    """The five measures of the LZ and ZDF rats, device values (DI in thousands)."""
    profiles, raw = pd.read_csv(gtt_style.PROFILES), pd.read_csv(gtt_style.RAW)
    table = clinical_indices(profiles, raw)
    columns = [column for column, *_ in MEASURES]
    table = table[[f"{c}_device" for c in columns]].set_axis(columns, axis=1)
    table["di_auc30"] = table["di_auc30"] / 1000.0
    return table.loc[LZ + ZDF]


def transform(values, scale):
    v = np.asarray(values, float)
    return np.log(v) if scale == "log" else np.arctanh(v) if scale == "fisher_z" else v


def index_panel(ax, values, ylabel, xlabel, scale, column):
    """Bars of the group mean +/- SD, the value of each rat, and the p of Student's t on the stated scale."""
    w = lines("bars")
    groups = [values.loc[LZ].to_numpy(float), values.loc[ZDF].to_numpy(float)]
    low = min(float(values.min()), *(g.mean() - g.std(ddof=1) for g in groups))
    high = max(float(values.max()), *(g.mean() + g.std(ddof=1) for g in groups))
    top = high * 1.6
    bottom = 0.0 if low >= 0 else min(low * 1.6, -0.08 * top)
    ax.set_ylim(bottom, top)
    for (x, color, edge), rats in zip(gtt_style.BAR_COLORS, (LZ, ZDF)):
        group = values.loc[rats].to_numpy(float)
        ax.bar(x, group.mean(), width=0.58, color=color, alpha=0.34, edgecolor=edge, linewidth=w["bar_edge"],
               zorder=2)
        ax.errorbar(x, group.mean(), yerr=group.std(ddof=1), fmt="none", ecolor=gtt_style.INK, elinewidth=w["error"],
                    capsize=w["capsize"], capthick=w["error"], zorder=3)
    for (x, color, _), rats in zip(gtt_style.BAR_COLORS, (LZ, ZDF)):
        ys = [float(values[rat]) for rat in rats]
        for rat, dx, y, (offset, ha, va) in zip(rats, (-0.13, 0.0, 0.13), ys, gtt_style.label_offsets(ys, top)):
            offset, ha, va = LABEL_OVERRIDE.get((column, rat), (offset, ha, va))
            ax.scatter(x + dx, y, s=352.5, marker=gtt_style.MARKERS[rat], facecolor=color, edgecolor="white",
                       linewidth=1.7, zorder=5)
            ax.annotate(gtt_style.RAT_LABELS[rat], (x + dx, y), textcoords="offset points", xytext=offset, ha=ha,
                        va=va, fontsize=gtt_style.RAT_LABEL_SIZE, color=gtt_style.INK, zorder=6)
    if bottom < 0:
        ax.axhline(0, color=gtt_style.REFERENCE, ls="--", lw=2.2, zorder=1)
    ax.set_xlim(-0.48, 1.48)
    ax.set_xticks([0, 1], labels=["LZ", "ZDF"])
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.set_ylabel(ylabel, labelpad=14)
    ax.set_xlabel(xlabel, labelpad=16)
    gtt_style.style_axis(ax)
    for spine in ax.spines.values():
        spine.set_linewidth(w["spine"])
    ax.tick_params(axis="both", which="major", width=w["tick_w"], length=w["tick_len"])
    ax.tick_params(axis="both", which="minor", width=0.75 * w["tick_w"], length=4 / 7 * w["tick_len"])
    p = float(stats.ttest_ind(transform(groups[1], scale), transform(groups[0], scale)).pvalue)
    span = top - bottom
    gtt_style.bracket(ax, top - 0.13 * span, 0.035 * span, top - 0.125 * span, p)
    return p


def make_room(fig, axes, k, short_label):
    """Move axes k and after to the right by the extra width of the y label of axes k over `short_label`, so that
    the label keeps the gap of a one-line label to the panel before it; the figure widens by the same amount."""
    renderer = fig.canvas.get_renderer()
    ax = axes[k]
    label = ax.get_ylabel()
    left = {}
    for name, text in (("short", short_label), ("label", label)):
        ax.set_ylabel(text)
        fig.canvas.draw()
        left[name] = ax.yaxis.label.get_window_extent(renderer).x0 / fig.dpi
    shift = max(0.0, left["short"] - left["label"])
    w, h = fig.get_size_inches()
    boxes = [a.get_position() for a in axes]
    fig.set_size_inches(w + shift, h)
    for i, (a, b) in enumerate(zip(axes, boxes)):
        x0 = b.x0 * w + (shift if i >= k else 0.0)
        a.set_position([x0 / (w + shift), b.y0, b.width * w / (w + shift), b.height])
    fig.canvas.draw()


def panels_c_to_g():
    """HOMA-IR, QUICKI, adapted Matsuda index, DI^C,AUC_30 and insulin–glucagon r of the LZ and ZDF rats."""
    table = index_table()
    gtt_style.use_arial()
    plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.sf": "Arial",
                         "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
    fig, axes = plt.subplots(1, len(MEASURES), figsize=(7.0 * len(MEASURES), 8.1))
    ps = {}
    for ax, (column, ylabel, xlabel, scale) in zip(axes, MEASURES):
        ps[column] = index_panel(ax, table[column].astype(float), ylabel, xlabel, scale, column)
    fig.subplots_adjust(left=0.05, right=0.975, bottom=0.235, top=0.965, wspace=0.42)
    make_room(fig, axes, [c for c, *_ in MEASURES].index("di_auc30"), DI_SHORT_LABEL)
    save(fig, "fig4_c_to_g", pdf_dpi="figure", bbox_inches="tight", pad_inches=0.1, facecolor="white",
         bbox_extra_artists=[ax.xaxis.label for ax in axes])
    print("  p: " + ", ".join(f"{c} {p:.4f}" for c, p in ps.items()))


# ---- h: the six GTT features selected most often ----

N_SHOWN = 6
GTT_TITLES = {"c_peptide_pulsatility_index": "C-peptide\npulsatility index",
              "c_peptide_response_cv_pct": "C-peptide\nresponse CV",
              "c_peptide_first_phase_dominance": "C-peptide first-\nphase dominance",
              "insulin_trend_r_squared": "Insulin trend R²",
              "c_peptide_peak_fold_change": "C-peptide\nfold change",
              "insulin_glucose_corr_r": "Insulin–glucose\ncorrelation"}
GTT_COLORS = {"LZ": "#607D8B", "ZDF": "#8A4F4A"}
# geometry (inches); the x range gives a bar the width in inches of a bar of panel a
AX_W, AX_H, COL_GAP, ROW_GAP = 3.50, 2.32, 0.30, 1.44
LEFT, RIGHT, BOTTOM = 1.46, 0.15, 0.62
PANEL_A_AX_W = 15.28299756097561 * (0.98488516411271 - 0.0957272939528368) / (3 + 2 * 0.126)
PANEL_A_X_RANGE = 2 * 0.31 + 2 + 2 * 0.05 * (2 * 0.31 + 2)
X_HALF = AX_W * PANEL_A_X_RANGE / PANEL_A_AX_W / 2


def top_gtt_features():
    """The six features selected most often by the perfect combinations (equivalent features merged), most first."""
    top = merged_recurrence(pd.read_csv(GTT_CLASSIFICATION / "scores_by_assignment.csv"),
                            pd.read_csv(GTT_CLASSIFICATION / "selected_features_true_labels.csv"))
    if top.fits.iloc[N_SHOWN - 1] == top.fits.iloc[N_SHOWN]:
        raise ValueError(f"tie at the top-{N_SHOWN} cut")
    features = list(top.feature.head(N_SHOWN))
    if set(features) != set(GTT_TITLES):
        raise ValueError(f"unexpected top features: {features}")
    return features


def gtt_zscores(features):
    """Values of the six LZ and ZDF rats as z-scores across the six (SD with ddof 0)."""
    X = pd.read_csv(GTT_FEATURES / "gtt_X.csv")
    X.index = pd.read_csv(GTT_FEATURES / "gtt_meta.csv").animal_id
    six = X.loc[LZ + ZDF, features].astype(float)
    return (six - six.mean()) / six.std(ddof=0)


def panel_h():
    """LZ and ZDF mean +/- SD of the z-scored values of the six features, each rat, and Hedges' g (ZDF minus LZ)."""
    features = top_gtt_features()
    z = gtt_zscores(features)
    if any(SHAP_GROUP.get(f, "C") != "C" for f in features):
        raise ValueError("the headers assume six hormone-dynamics features")
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42})
    groups = {"LZ": LZ, "ZDF": ZDF}
    extremes = [abs(float(v)) for v in z.to_numpy().ravel()]
    for feature in features:
        for rats in groups.values():
            m, s = z.loc[rats, feature].mean(), z.loc[rats, feature].std(ddof=1)
            extremes += [abs(m - s), abs(m + s)]
    y_lim = max(2.0, np.ceil(max(extremes) * 2) / 2 + 0.25)

    W = PANEL_A_LINES
    width = LEFT + 3 * AX_W + 2 * COL_GAP + RIGHT
    height = 2 * (HEADER_HEIGHT + HEADER_GAP) + 2 * AX_H + (ROW_GAP - HEADER_HEIGHT - HEADER_GAP) + BOTTOM
    fig = plt.figure(figsize=(width, height))
    x = np.arange(2)
    for k, feature in enumerate(features):
        r, c = divmod(k, 3)
        ax_top = (HEADER_HEIGHT + HEADER_GAP) + r * (AX_H + ROW_GAP)
        x0 = LEFT + c * (AX_W + COL_GAP)
        ax = fig.add_axes([x0 / width, 1 - (ax_top + AX_H) / height, AX_W / width, AX_H / height])
        data = [z.loc[rats, feature].to_numpy(float) for rats in groups.values()]
        ax.bar(x, [d.mean() for d in data], yerr=[d.std(ddof=1) for d in data], color=list(GTT_COLORS.values()),
               edgecolor="black", linewidth=W["bar_edge"], alpha=0.38, width=0.62, capsize=W["capsize"],
               error_kw={"elinewidth": W["error"], "capthick": W["error"], "ecolor": "black", "zorder": 4}, zorder=2)
        for i, (name, d) in enumerate(zip(GTT_COLORS, data)):
            ax.scatter(i + np.array([-0.12, 0.0, 0.12]), d, s=POINT_SIZE, color=GTT_COLORS[name], edgecolor="black",
                       linewidth=1.0, zorder=3)
        ax.axhline(0, color="black", linewidth=1.8, zorder=1)
        g = hedges_g(data[0], data[1])
        x_g, ha = (0.96, "right") if data[1].mean() < 0 else (0.04, "left")     # over the group below zero
        ax.text(x_g, 0.95, f"g(ZDF-LZ)\n={g:+.2f}", transform=ax.transAxes, ha=ha, va="top", multialignment="center",
                fontsize=ANNOTATION_SIZE, color=HEDGES_COLOR, linespacing=1.1)
        ax.set_xlim(0.5 - X_HALF, 0.5 + X_HALF)
        ax.set_ylim(-y_lim, y_lim)
        ax.set_yticks([-2, -1, 0, 1, 2])
        ax.set_xticks(x, labels=list(GTT_COLORS) if r == 1 else ["", ""])
        ax.tick_params(axis="x", length=W["tick_len"], width=W["tick_w"], direction="out", labelsize=X_TICK_SIZE,
                       colors=TEXT_COLOR, labelbottom=(r == 1))
        ax.tick_params(axis="y", length=W["tick_len"], width=W["tick_w"], direction="out", labelsize=Y_TICK_SIZE,
                       colors=TEXT_COLOR, labelleft=(c == 0))
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(W["spine"])
        header(fig, x0 / width, 1 - (ax_top - HEADER_GAP) / height, AX_W / width, HEADER_HEIGHT / height,
               (x0 + TAG_WIDTH / 2) / width, (x0 + TAG_WIDTH + (AX_W - TAG_WIDTH) / 2) / width, "Axis 3",
               GTT_TITLES[feature], TITLE_SIZE, GROUP_COLORS["C"])
    mid = HEADER_HEIGHT + HEADER_GAP + (2 * AX_H + ROW_GAP) / 2
    fig.text(0.38 / width, 1 - mid / height, "Feature z-score", rotation=90, ha="center", va="center",
             fontsize=Y_LABEL_SIZE, color=TEXT_COLOR)
    save(fig, "fig4_h", facecolor="white", bbox_inches="tight", pad_inches=0.04)


# ---- i: volcano plots of every candidate feature ----

NOT_SIGNIFICANT, MUTED = "#D9D9D9", "#8A8A8A"
VOLCANO_X_LIM = {"Fed state": 5.0, "GTT": 8.0}
VOLCANO_Y_LIM = {"Fed state": 3.0, "GTT": 5.0}
VOLCANO_PANELS = [("Fed state", "OZ–LZ"), ("Fed state", "ZDF–LZ"), ("Fed state", "ZDF–OZ"), ("GTT", "ZDF–LZ")]
# measurement group of every candidate feature, from its type and name (gives the group of SI Table S9 for the 20
# fed features there)
DYNAMIC_TYPES = {"Oscillation patterns", "Inter-biomarker correlations", "Peak kinetics", "Peak dynamics",
                 "Rate / trend dynamics", "Biphasic response", "Glucagon suppression"}
DYNAMIC_KEYS = ("_cv", "_std", "_range", "correlation", "corr_", "coherence", "reciprocity", "precision", "stability",
                "responsiveness", "peak", "excursion", "above_baseline")


def measurement_group(feature, kind):
    """A reference glucose, B hormone levels, C hormone dynamics."""
    if kind == "Glucose context":
        return "A"
    if kind in DYNAMIC_TYPES or any(key in feature for key in DYNAMIC_KEYS):
        return "C"
    return "B"


def bh(p):
    """Benjamini–Hochberg q values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def volcano_values():
    """Hedges' g (second minus first phenotype) and Student's t p of every candidate feature: fed state (nine rats,
    160 features, three pairs) and GTT (six LZ and ZDF rats, 181 features, a missing value replaced by the median of
    the six); BH q over the features of each pair."""
    types = pd.read_csv(MAP)
    fed = pd.read_csv(FED_FEATURES / "fedstate_X.csv")
    fed_meta = pd.read_csv(FED_FEATURES / "fedstate_meta.csv")
    fed.index = fed_meta.animal_id
    fed_y = fed_meta.rat_type.map(PHENOTYPE_LABELS).to_numpy()
    gtt = pd.read_csv(GTT_FEATURES / "gtt_X.csv")
    gtt_meta = pd.read_csv(GTT_FEATURES / "gtt_meta.csv")
    gtt.index = gtt_meta.animal_id
    gtt_y = gtt_meta.rat_type.map(PHENOTYPE_LABELS).to_numpy()
    keep = np.isin(gtt_y, ["LZ", "ZDF"])
    gtt, gtt_y = gtt.loc[keep], gtt_y[keep]
    gtt = gtt.fillna(gtt.median())
    shown = {"Fed state": {f for f, _, _ in FED_PANELS}, "GTT": set(top_gtt_features())}
    rows = []
    for state, X, y, key, pairs in [("Fed state", fed, fed_y, "Fed", [("LZ", "OZ"), ("LZ", "ZDF"), ("OZ", "ZDF")]),
                                    ("GTT", gtt, gtt_y, "GTT", [("LZ", "ZDF")])]:
        X = X.loc[:, X.max() > X.min()]                     # constant features dropped
        Z = (X - X.mean()) / X.std(ddof=0)
        kind = types[types.state == key].set_index("feature").type
        if key == "Fed" and any(measurement_group(f, kind[f]) != g for f, g in SHAP_GROUP.items()):
            raise ValueError("the measurement-group rule does not give the groups of Table S9")
        for a, b in pairs:
            va, vb = Z[y == a].to_numpy(), Z[y == b].to_numpy()
            with warnings.catch_warnings():         # features with nearly equal values in the six or nine rats
                warnings.simplefilter("ignore", RuntimeWarning)
                p = np.nan_to_num(stats.ttest_ind(vb, va, axis=0).pvalue, nan=1.0)
            g = [hedges_g(va[:, j], vb[:, j]) for j in range(Z.shape[1])]
            rows.append(pd.DataFrame({"state": state, "pair": f"{b}–{a}", "feature": Z.columns, "hedges_g": g, "p": p,
                                      "q_bh": bh(p), "shown": Z.columns.isin(shown[state]),
                                      "measure": [GROUP_NAMES[measurement_group(f, kind[f])] for f in Z.columns]}))
    return pd.concat(rows, ignore_index=True)


def volcano_style(ax, labelsize):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(PANEL_A_LINES["spine"])
    ax.tick_params(length=PANEL_A_LINES["tick_len"], width=PANEL_A_LINES["tick_w"], direction="out",
                   colors=TEXT_COLOR)
    ax.tick_params(axis="both", labelsize=labelsize)


def panel_i():
    """Hedges' g against -log10 p of every candidate feature; coloured by measurement group if p < 0.05, ringed: the
    features of panels a and h; dashed line p = 0.05, solid line the BH critical value where features pass."""
    values = volcano_values()
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True})
    ax_w, ax_h, gap_x, left, right = 3.80, 2.30, 1.05, 1.05, 0.15
    legend_h, title_h, tick_h, xlabel_h = 0.50, 0.45, 0.42, 0.50
    width = left + 2 * ax_w + gap_x + right
    height = legend_h + 2 * (title_h + ax_h) + tick_h + tick_h + xlabel_h
    fig = plt.figure(figsize=(width, height))
    colors = {GROUP_NAMES[g]: GROUP_COLORS[g] for g in GROUPS}
    for k, (state, pair) in enumerate(VOLCANO_PANELS):
        r, c = divmod(k, 2)
        x0 = left + c * (ax_w + gap_x)
        y0 = height - legend_h - (r + 1) * (title_h + ax_h) - r * tick_h
        ax = fig.add_axes([x0 / width, y0 / height, ax_w / width, ax_h / height])
        d = values[(values.state == state) & (values.pair == pair)]
        xl, yl = VOLCANO_X_LIM[state], VOLCANO_Y_LIM[state]
        x = d.hedges_g.clip(-xl * 0.96, xl * 0.96)
        yv = (-np.log10(d.p)).clip(upper=yl * 0.97)
        clipped = d.hedges_g.abs() > xl * 0.96              # drawn at the edge as a triangle
        sig = d.p < 0.05
        ax.scatter(x[~sig & ~clipped], yv[~sig & ~clipped], s=26, color=NOT_SIGNIFICANT, lw=0, zorder=1)
        for measure, color in colors.items():
            m = sig & (d.measure == measure)
            for marker, mm in (("o", m & ~clipped), (">", m & clipped & (d.hedges_g > 0)),
                               ("<", m & clipped & (d.hedges_g < 0))):
                ax.scatter(x[mm], yv[mm], s=48, marker=marker, color=color, edgecolor="black", lw=0.5, zorder=3)
        ax.scatter(x[d.shown], yv[d.shown], s=190, facecolor="none", edgecolor="black", lw=1.4, zorder=4)
        ax.axhline(-np.log10(0.05), color=MUTED, lw=1.4, ls=(0, (4, 3)), zorder=0)
        ax.axvline(0, color=MUTED, lw=1.0, zorder=0)
        n_pass = int((d.q_bh < 0.05).sum())
        if n_pass:
            critical = 0.05 * n_pass / len(d)
            if not ((d.p[d.q_bh < 0.05] <= critical).all() and (d.p[d.q_bh >= 0.05] > critical).all()):
                raise ValueError("BH critical value does not separate the passing features")
            ax.axhline(-np.log10(critical), color=TEXT_COLOR, lw=1.4, zorder=0)
            ax.text(0.4, -np.log10(critical) + 0.06, "FDR 5%", fontsize=ANNOTATION_SIZE * 0.75, color=TEXT_COLOR,
                    style="italic", ha="left", va="bottom")
        ax.set_xlim(-xl, xl)
        ax.set_ylim(0, yl)
        ax.set_xticks(np.arange(-xl + (xl % 2), xl + 0.01, 2 if state == "Fed state" else 4))
        ax.set_yticks(range(int(yl) + 1))
        volcano_style(ax, ANNOTATION_SIZE * 1.1)
        fig.text((x0 + ax_w / 2) / width, (y0 + ax_h + 0.10) / height, f"{state}, {pair}", fontsize=TITLE_SIZE,
                 color=TEXT_COLOR, ha="center", va="bottom")
        n_sig = int(sig.sum())
        ax.text(0.5, 0.96, f"{n_sig} of {len(d)} at p < 0.05\nchance {0.05 * len(d):.0f}\n"
                           f"{n_pass} at q < 0.05 (BH)",
                transform=ax.transAxes, ha="center", va="top", fontsize=ANNOTATION_SIZE * 0.75, color=TEXT_COLOR,
                style="italic", linespacing=1.2, zorder=2,
                bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=1.5))
        print(f"  {state}, {pair}: {n_sig} of {len(d)} at p < 0.05, {n_pass} at q < 0.05")
    fig.text(left / width - 0.75 / width, (height - legend_h - title_h - ax_h - tick_h / 2) / height, "−log10 p",
             rotation=90, fontsize=TITLE_SIZE, color=TEXT_COLOR, ha="center", va="center")
    fig.text((left + ax_w + gap_x / 2) / width, 0.0, "Hedges' g (first minus second phenotype of the pair)",
             fontsize=TITLE_SIZE, color=TEXT_COLOR, ha="center", va="bottom")
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="none", markersize=9, markerfacecolor=NOT_SIGNIFICANT,
                                   markeredgecolor="none", label="p ≥ 0.05")],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=ANNOTATION_SIZE,
               handletextpad=0.1)
    save(fig, "fig4_i", facecolor="white", bbox_inches="tight", pad_inches=0.04)


# ---- j: sampling designs at which the differences are kept ----

# GTT designs of the panel (src/sampling_density.py) and their post-injection samples, 8/3 min apart
J_GTT_DESIGNS = {"full": list(range(24)), "every2": [0, 2, 4, 6, 8, 10, 11, 13, 15, 17, 19, 21, 23],
                 "every3": [0, 3, 6, 9, 11, 14, 17, 20, 23], "draws5": [0, 6, 11, 17, 23], "draws3": [0, 11, 23]}
J_FED_INTERVALS = [2.5, 5.0, 7.5, 10.0, 15.0, 30.0]
GTT_POS = [0, 1, 2, 4, 5]                    # 2.7, ~5, ~8, 15, 30 min: one position per interval, shared with the fed
FED_POS = [0, 1, 2, 3, 4, 5]                 # 2.5, 5, 7.5, 10, 15, 30 min
GTT_TOP_TICKS = ["2.7", "5", "8", "15", "30"]
FED_TICKS = ["2.5", "5", "7.5", "10", "15", "30"]
J_GTT_LABELS = {"c_peptide_pulsatility_index": "C-peptide pulsatility index",
                "c_peptide_response_cv_pct": "C-peptide response CV",
                "c_peptide_first_phase_dominance": "C-peptide first-phase dominance",
                "insulin_trend_r_squared": "Insulin trend R²",
                "c_peptide_peak_fold_change": "C-peptide fold change",
                "insulin_glucose_corr_r": "Insulin–glucose correlation"}
FIRST_PHASE = "c_peptide_first_phase_dominance"   # undefined without a post-injection sample in its 0–10-min window
# the fed glucose average is left out: the glucometer values at 0 and 30 min are in every design
J_FED_LABELS = {"beta_cell_insulin_cpeptide_correlation": "β-cell insulin/C-peptide coupling",
                "c_peptide_glucose_efficiency": "C-peptide–glucose efficiency",
                "glucagon_auc_glucose_corrected": "Glucose-corrected glucagon AUC",
                "c_peptide_osc_frequency": "C-peptide oscillation frequency",
                "c_peptide_osc_signal_entropy": "Inverse C-peptide fluctuation amplitude"}
FED_PAIR_NAMES = ["OZ-LZ", "ZDF-LZ", "ZDF-OZ"]
J_SIZE_IN = (14.2, 10.44)
J_STYLE = dict(dot="#91796C", bar="#E2D7CF", bar_lw=4.5, cross="#7A7A7A", shade="#F2F2F2", ring=1.4, size=340)
J_FONT, J_LABEL, J_SMALL = gtt_style.TICK_SIZE, gtt_style.LABEL_SIZE, gtt_style.P_SIZE
HEADER_PAD = 0.18                            # block-title box padding, fraction of the font size
HEADER_BOX = dict(boxstyle=f"round,pad={HEADER_PAD},rounding_size=0.35", facecolor="#855858", alpha=0.30,
                  edgecolor="none")


def status(p):
    return "undef" if not np.isfinite(p) else ("sig" if p < 0.05 else "ns")


def run_end(states):
    """Index of the coarsest design up to which every design separated the groups (-1 if not the finest)."""
    end = -1
    for i, s in enumerate(states):
        if s != "sig":
            break
        end = i
    return end


def gtt_rows():
    """(label, states) of the six features of panel h, in its order: p < 0.05 (sig), not (ns) or undefined, ZDF vs LZ,
    at each design (unsmoothed profile)."""
    table = pd.read_csv(SAMPLING / "gtt_separation.csv").set_index(["design", "feature"])
    return [(J_GTT_LABELS[f], [status(float(table.loc[(d, f), "p"])) for d in J_GTT_DESIGNS])
            for f in top_gtt_features()]


def fed_rows():
    """(label, states) of the fed features of panel a: at each design, sig when every phenotype pair that differed on
    the full record still differs (all three pairs for a feature with none), undef when none is defined, ns
    otherwise."""
    table = pd.read_csv(SAMPLING / "fed_separation.csv").set_index(["interval_min", "feature", "pair"])
    rows = []
    for feature, label in J_FED_LABELS.items():
        per_pair = {pair: [status(float(table.loc[(i, feature, pair), "p"])) for i in J_FED_INTERVALS]
                    for pair in FED_PAIR_NAMES}
        pairs = [pair for pair in FED_PAIR_NAMES if per_pair[pair][0] == "sig"] or FED_PAIR_NAMES
        states = []
        for i in range(len(J_FED_INTERVALS)):
            s = [per_pair[pair][i] for pair in pairs]
            states.append("undef" if set(s) == {"undef"} else "sig" if s.count("sig") == len(s) else "ns")
        rows.append((label, states))
    return rows


def draw_dots(ax, y, xs, states):
    st = J_STYLE
    end = run_end(states)
    if end >= 1:
        ax.plot([xs[0], xs[end]], [y, y], color=st["bar"], lw=st["bar_lw"], solid_capstyle="round", zorder=2)
    for x, s in zip(xs, states):
        if s == "sig":
            ax.scatter(x, y, s=st["size"], color=st["dot"], edgecolor="white", linewidth=st["ring"], zorder=4)
        elif s == "ns":
            ax.scatter(x, y, s=st["size"], facecolor="white", edgecolor=st["dot"], linewidth=2.4, zorder=4)
        else:
            ax.scatter(x, y, s=st["size"] * 0.77, marker="x", color=st["cross"], linewidth=3.0, zorder=4)


def fit_axes(fig, ax, pad=0.1, rounds=8):
    """Move the axes so that everything drawn fills the figure up to `pad` inches."""
    W, H = fig.get_size_inches()
    for _ in range(rounds):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        x0, y0, x1, y1 = ax.get_position().extents
        x0 += (pad - bb.x0) / W
        x1 -= (bb.x1 - (W - pad)) / W
        y0 += (pad - bb.y0) / H
        y1 -= (bb.y1 - (H - pad)) / H
        ax.set_position([x0, y0, x1 - x0, y1 - y0])


def panel_j():
    """For each feature of panels a and h, the designs at which the group difference is significant (filled), not
    (open) or not defined (x); the line runs over the designs from the finest on at which it is significant. One
    interval axis at the bottom (the GTT designs, 2.7, ~5, ~8, 15 and 30 min apart, share the columns of the fed-state
    intervals); grey band, the conventional blood-draw designs."""
    gtt_style.use_arial()
    gtt = gtt_rows()
    fed = fed_rows()
    # the band label goes on the longest run of rows (GTT rows and the fed title row) whose line stops before 15 min
    blocked = {i for i, (_, states) in enumerate(gtt) if run_end(states) >= list(J_GTT_DESIGNS).index("draws5")}
    best, run = [], []
    for i in range(len(gtt) + 1):
        run = [] if i in blocked else run + [i]
        best = run if len(run) > len(best) else best
    band_label_y = (best[0] + best[-1]) / 2
    early = {i for i, d in enumerate(J_GTT_DESIGNS) if not any(0 < k * 8 / 3 <= 10 for k in J_GTT_DESIGNS[d])}
    gtt = [(label, ["undef" if (i in early and label == J_GTT_LABELS[FIRST_PHASE]) else s
                    for i, s in enumerate(states)]) for label, states in gtt]

    st = J_STYLE
    fig, ax = plt.subplots(figsize=J_SIZE_IN)
    fig.subplots_adjust(left=0.45, right=0.97, top=0.88, bottom=0.12)
    label_at = ax.get_yaxis_transform()
    ys_gtt = list(range(len(gtt)))
    fed_title_y = len(gtt)
    ys_fed = [fed_title_y + 1 + i for i in range(len(fed))]
    ax.axvspan(3.5, 5.5, color=st["shade"], zorder=0, lw=0)
    row_labels = []
    for ys, rows, xs in ((ys_gtt, gtt, GTT_POS), (ys_fed, fed, FED_POS)):
        for y, (label, states) in zip(ys, rows):
            draw_dots(ax, y, xs, states)
            row_labels.append(ax.text(-0.015, y, label, transform=label_at, ha="right", va="center", fontsize=J_FONT,
                                      color=gtt_style.INK))
    ax.text(3.2, band_label_y, "conventional\nsampling", rotation=90, ha="center", va="center", fontsize=J_SMALL,
            color="#555555", linespacing=1.0)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(ys_fed[-1] + 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xticks(FED_POS, labels=FED_TICKS)
    top = ax.secondary_xaxis("top")
    top.set_xticks(GTT_POS, labels=GTT_TOP_TICKS)
    for axis in (ax, top):
        axis.tick_params(axis="x", labelsize=J_FONT, length=8, width=2.0, color=gtt_style.INK,
                         labelcolor=gtt_style.INK, pad=6)
    for side in ("left", "right"):
        ax.spines[side].set_visible(False)
    for spine in (ax.spines["bottom"], ax.spines["top"], top.spines["top"]):
        spine.set_color(gtt_style.INK)
        spine.set_linewidth(2.4)
    ax.set_xlabel("Sampling interval (min)", fontsize=J_LABEL, labelpad=6, color=gtt_style.INK)
    handles = [Line2D([], [], ls="", marker="o", ms=19, color=st["dot"], label="p < 0.05"),
               Line2D([], [], ls="", marker="o", ms=19, mfc="white", mec=st["dot"], mew=2.4, label="p ≥ 0.05"),
               Line2D([], [], ls="", marker="x", ms=15, color=st["cross"], mew=3.0, label="not defined")]
    legend = ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(-0.015, -0.01),
                       bbox_transform=ax.transAxes, ncol=3, frameon=False, fontsize=J_SMALL, handlelength=0.8,
                       handletextpad=0.3, columnspacing=0.6, borderaxespad=0.0, borderpad=0.1)
    fit_axes(fig, ax)
    # block titles left-aligned with the longest row label, in the label column
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axbox = ax.get_window_extent(renderer)
    left_px = min(t.get_window_extent(renderer).x0 for t in row_labels) + HEADER_PAD * J_FONT * fig.dpi / 72
    for y, title in ((0.0, "GTT"), (fed_title_y, "Fed state")):
        ax.text((left_px - axbox.x0) / axbox.width, y, title, transform=label_at, ha="left", va="center",
                fontsize=J_FONT, color=gtt_style.INK, bbox=HEADER_BOX)
    # legend row centred on the axis label
    legend.set_loc("center right")
    y_mid = 0.0
    for _ in range(3):
        legend.set_bbox_to_anchor((-0.015, y_mid), transform=ax.transAxes)
        fig.canvas.draw()
        title_box = ax.xaxis.label.get_window_extent(renderer)
        legend_text = legend.get_texts()[0].get_window_extent(renderer)
        y_mid += ((title_box.y0 + title_box.y1) - (legend_text.y0 + legend_text.y1)) / 2 / axbox.height
    # the layout above is fitted with the GTT intervals on the top axis; the paper's panel keeps that page and the top
    # line but not the GTT ticks and numbers
    def page(dpi):
        fig.set_dpi(dpi)
        top.tick_params(axis="x", which="both", top=True, labeltop=True)
        fig.canvas.draw()
        bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(plt.rcParams["savefig.pad_inches"])
        top.tick_params(axis="x", which="both", top=False, labeltop=False)
        return bbox
    save(fig, "fig4_j", pdf_dpi=72, page=page, facecolor="white")
    for name, rows in (("GTT", gtt), ("fed", fed)):
        for label, states in rows:
            print(f"  {name} {label:42s} " + " ".join({"sig": "*", "ns": "o", "undef": "x"}[s] for s in states))


# ---- k: hormone family and feature type of the selected features ----

FAMILIES = ["Insulin", "C-peptide", "Glucagon", "Glucose", "Hormone + glucose", "Cross-hormone"]
SHARED_TYPES = ["Glucose context", "AUC / exposure", "Cell-function / clinical indices", "Basic device metrics",
                "Oscillation patterns", "Inter-biomarker correlations", "Peak kinetics", "Peak dynamics",
                "Rate / trend dynamics", "Glucose-adjusted response"]
GTT_ONLY = ["Pre-injection baseline", "Biphasic response", "Glucagon suppression"]
STATES = ["GTT", "Fed"]
STATE_LABELS = {"GTT": "GTT", "Fed": "Fed state"}
STATE_COLORS = {"GTT": "#2F6FA7", "Fed": "#D08A2E"}
TABLE_LABEL, TABLE_HEADER, GRID = 21.2, 24.7, "#E3E3E3"
ROW_H, COL_W, PAD, BLOCK_GAP = 0.54, 1.40, 0.15, 0.00     # inches
MAX_D = 0.40 * 72                                        # points: circle diameter of the largest share


def selections():
    """Selected features of every fitted model, each with weight 1/K (K features selected by the model): GTT, the
    28 perfect combinations x 6 folds; fed state, mRMR + L2 logistic regression x 9 folds."""
    scores = pd.read_csv(GTT_CLASSIFICATION / "scores_by_assignment.csv")
    perfect = scores[scores.true_labels & (scores.macro_f1 == 1)][["selector", "classifier"]]
    gtt = pd.read_csv(GTT_CLASSIFICATION / "selected_features_true_labels.csv").merge(perfect)
    gtt = gtt.assign(model=gtt.selector + "+" + gtt.classifier + "|" + gtt.animal_id,
                     feature=gtt.selected_features.str.split("|")).explode("feature")
    fed = pd.read_csv(FED / "data" / "classification" / "selected_features.csv")
    fed = fed[(fed.selector == "mrmr") & (fed.classifier == "LogReg_L2")].assign(model=lambda d: d.fold.astype(str))
    slots = {}
    for state, table in (("GTT", gtt), ("Fed", fed)):
        slots[state] = table.assign(weight=1 / table.groupby("model").feature.transform("size"))[["model", "feature",
                                                                                                    "weight"]]
    return slots


def shares(candidates, slots, key):
    """Percentage of the selections (models weighted equally) in each family or type."""
    group = slots.feature.map(candidates.set_index("feature")[key])
    if group.isna().any():
        raise ValueError("a selected feature is not a candidate")
    return 100 * slots.assign(group=group).groupby("group").weight.sum() / slots.model.nunique()


def selection_tables():
    candidates = pd.read_csv(MAP)
    slots = selections()
    family = pd.DataFrame({s: shares(candidates[candidates.state == s], slots[s], "family") for s in STATES})
    kind = pd.DataFrame({s: shares(candidates[candidates.state == s], slots[s], "type") for s in STATES})
    family = family.reindex(FAMILIES).fillna(0)
    kind = kind.reindex(SHARED_TYPES + GTT_ONLY).fillna(0)
    if not (np.allclose(family.sum(), 100) and np.allclose(kind.sum(), 100)):
        raise ValueError("shares do not add up to 100 %")
    fed_groups = set(candidates[candidates.state == "Fed"][["family", "type"]].to_numpy().ravel())
    return family, kind, fed_groups


def bubble_table(ax, table, x0, y0, fed_groups, v_ref):
    """Rows of `table` from (x0, y0) down (inches): frame, column divider, row lines, circles and shares; "–" where
    the fed state has no candidate feature of the row."""
    frame = lines("tables")["spine"]
    n = len(table)
    for k in range(1, n):
        ax.plot([x0, x0 + 2 * COL_W], [y0 + k * ROW_H] * 2, color=GRID, lw=1.2, zorder=1, solid_capstyle="butt")
    ax.add_patch(Rectangle((x0, y0), 2 * COL_W, n * ROW_H, facecolor="none", edgecolor="black", lw=frame, zorder=3))
    ax.plot([x0 + COL_W] * 2, [y0, y0 + n * ROW_H], color="black", lw=frame, zorder=3, solid_capstyle="butt")
    for i, row in enumerate(table.index):
        y = y0 + (i + 0.5) * ROW_H
        ax.text(x0 - PAD, y, row, ha="right", va="center", fontsize=TABLE_LABEL, color=TEXT_COLOR)
        for j, state in enumerate(STATES):
            center = x0 + (j + 0.5) * COL_W
            if state == "Fed" and row not in fed_groups:
                ax.text(center, y, "–", ha="center", va="center", fontsize=TABLE_LABEL, color=TEXT_COLOR)
                continue
            v = float(table.at[row, state])
            if v <= 0:
                continue
            d = MAX_D * np.sqrt(v / v_ref)
            ax.scatter([center - 0.22 * COL_W], [y], s=d ** 2, color=STATE_COLORS[state], linewidths=0, zorder=4)
            ax.text(center - 0.02 * COL_W, y, "<1%" if v < 0.5 else f"{v:.0f}%", ha="left", va="center",
                    fontsize=TABLE_LABEL, color=TEXT_COLOR, zorder=5)


def column_headers(ax, title, x0, y0):
    """'Selected features' with a rule, then the table title (italic) and 'GTT' | 'Fed state'; two rows from y0."""
    frame = lines("tables")["spine"]
    ax.text(x0 + COL_W, y0 + 0.45 * ROW_H, "Selected features", ha="center", va="center", fontsize=TABLE_LABEL,
            color=TEXT_COLOR)
    ax.plot([x0 + 0.06 * COL_W, x0 + 1.94 * COL_W], [y0 + 0.92 * ROW_H] * 2, color="black", lw=frame,
            solid_capstyle="butt")
    widths = [text_width(STATE_LABELS[s], TABLE_HEADER) for s in STATES]
    if COL_W - (widths[0] + widths[1]) / 2 <= 0.15 or widths[1] >= COL_W + 0.06:
        raise ValueError("column headers do not fit")
    for j, state in enumerate(STATES):
        ax.text(x0 + (j + 0.5) * COL_W, y0 + 1.5 * ROW_H, STATE_LABELS[state], ha="center", va="center",
                fontsize=TABLE_HEADER, color=TEXT_COLOR)
    ax.text(x0 - PAD, y0 + 1.5 * ROW_H, title, ha="right", va="center", fontsize=TABLE_HEADER, color=TEXT_COLOR,
            style="italic")


def panel_k():
    """Share of the selections (models weighted equally) by hormone family, GTT-only feature type and feature type;
    circle area proportional to the share, one size scale for the three tables."""
    family, kind, fed_groups = selection_tables()
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "ps.fonttype": 42})
    left_a = max([text_width(s, TABLE_LABEL) for s in FAMILIES + GTT_ONLY]
                 + [text_width(t, TABLE_HEADER, "italic") for t in ("Hormone family", "GTT-only feature types")]) \
        + 2 * PAD
    left_b = max([text_width(s, TABLE_LABEL) for s in SHARED_TYPES]
                 + [text_width("Feature type", TABLE_HEADER, "italic")]) + 2 * PAD
    x_a = left_a
    x_b = x_a + 2 * COL_W + BLOCK_GAP + left_b
    width = x_b + 2 * COL_W + 0.1
    top = 0.05
    n_rows = 2 + len(SHARED_TYPES)                    # = 2 + families + 1 + GTT-only
    height = top + n_rows * ROW_H + 0.1
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    v_ref = max(family.to_numpy().max(), kind.to_numpy().max())
    column_headers(ax, "Hormone family", x_a, top)
    bubble_table(ax, family, x_a, top + 2 * ROW_H, fed_groups, v_ref)
    y_only = top + (2 + len(FAMILIES)) * ROW_H
    ax.text(x_a - PAD, y_only + 0.55 * ROW_H, "GTT-only feature types", ha="right", va="center",
            fontsize=TABLE_HEADER, color=TEXT_COLOR, style="italic")
    bubble_table(ax, kind.loc[GTT_ONLY], x_a, y_only + ROW_H, fed_groups, v_ref)
    column_headers(ax, "Feature type", x_b, top)
    bubble_table(ax, kind.loc[SHARED_TYPES], x_b, top + 2 * ROW_H, fed_groups, v_ref)
    save(fig, "fig4_k", facecolor="white", bbox_inches="tight", pad_inches=0.04)


def main():
    try:
        findfont(FontProperties(family="Arial"), fallback_to_default=False)
    except ValueError:
        sys.exit("fig4.py needs the Arial font: the layout checks measure the text in Arial (see README.md).")
    for draw in (panel_a, panel_b, panels_c_to_g, panel_h, panel_i, panel_j, panel_k):
        with plt.rc_context():          # every panel starts from the default settings
            draw()


if __name__ == "__main__":
    main()
