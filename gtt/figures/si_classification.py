#!/usr/bin/env python3
"""SI figures of the GTT classification.

classification      macro-F1 of the 81 combinations and the exact label test (outputs/figures/si_macro_f1_heatmap,
                    si_label_test_ecdf, si_label_test_null)
feature_recurrence  features selected by the perfect combinations: by held-out rat (si_feature_recurrence_by_rat), their
                    z-scores in each rat (si_feature_zscores), and the principal components of all 181 features
                    (si_feature_pca)

Every figure is written as .pdf and .png.

Input   data/classification/scores_by_assignment.csv, selected_features_true_labels.csv,
        data/features/gtt_X.csv, gtt_meta.csv

    python figures/si_classification.py
"""
import sys

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb, to_rgba
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from figure_style import (BORDER, FONT_SIZE, LZ, MARKERS, RATS, ROOT, ROW_HEIGHT, ZDF, label_margin, save,
                          style_table_axis)

sys.path.insert(0, str(ROOT / "src"))
from summarize import assignment_maxima, merged_recurrence  # noqa: E402
from nested_cv import TRUE_ASSIGNMENT  # noqa: E402
from pca_silhouette import standardized_features  # noqa: E402

CLASSIFICATION = ROOT / "data" / "classification"
FEATURES = ROOT / "data" / "features"


# ---- macro-F1 of the 81 combinations and the exact label test ----

SCORES = CLASSIFICATION / "scores_by_assignment.csv"
SELECTORS = ["anova", "elastic_net", "kruskal", "lasso", "mrmr", "mutual_info", "relieff", "rf_importance", "rfe"]
CLASSIFIERS = ["DecisionTree", "KNN", "LDA", "LogReg_L1", "LogReg_L2", "NaiveBayes", "RandomForest", "SVM_linear",
               "SVM_rbf"]
CMAP = LinearSegmentedColormap.from_list("blue", ["#f7fbff", "#e5f0fa", "#c9dff2", "#94bfdc", "#5f98c3"])
TEXT, EDGE, LINE_WIDTH = "#111111", "black", 1.8
SET_LABEL, SET_COLOR = "Expanded (181 features)", "#3B6FB6"


def heatmap(scores):
    true = scores[scores.true_labels]
    matrix = true.pivot(index="selector", columns="classifier", values="macro_f1").reindex(index=SELECTORS,
                                                                                         columns=CLASSIFIERS)
    perfect = [(s, c) for s in SELECTORS for c in CLASSIFIERS if matrix.loc[s, c] == 1.0]
    plt.rcParams.update({"font.family": "Arial", "font.size": 12, "axes.labelsize": 13.5, "axes.titlesize": 15,
                         "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "figure.dpi": 150,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 5.8), facecolor="white")
    edges = np.arange(10) - 0.5
    image = ax.pcolormesh(edges, edges, matrix.to_numpy(), cmap=CMAP, vmin=0, vmax=1, shading="flat",
                          edgecolors="face", linewidth=0.1, antialiased=False, rasterized=False)
    ax.set_xlim(-0.5, 8.5)
    ax.set_ylim(8.5, -0.5)
    ax.set_aspect("auto")
    for i, selector in enumerate(SELECTORS):
        for j, classifier in enumerate(CLASSIFIERS):
            value = float(matrix.loc[selector, classifier])
            bold = (selector, classifier) in perfect
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=10.5 if bold else 9.3,
                    fontweight="bold" if bold else "normal", color="white" if value > 0.72 else "#1f2933")
    for selector, classifier in perfect:
        ax.add_patch(patches.Rectangle((CLASSIFIERS.index(classifier) - 0.5, SELECTORS.index(selector) - 0.5), 1, 1,
                                       fill=False, edgecolor="black", linewidth=LINE_WIDTH, clip_on=False))
    ax.add_patch(patches.Rectangle((-0.5, -0.5), 9, 9, fill=False, edgecolor="black", linewidth=LINE_WIDTH,
                                   clip_on=False))
    ax.set_xticks(range(9), CLASSIFIERS, rotation=45, ha="right")
    ax.set_yticks(range(9), SELECTORS)
    ax.set_xlabel("Classifier")
    ax.set_ylabel("Feature selector")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.035)
    cbar.solids.set_rasterized(False)
    cbar.solids.set_edgecolor("face")
    cbar.set_label("Macro-F1", fontsize=10.125)
    cbar.set_ticks(np.linspace(0, 1, 6))
    cbar.ax.tick_params(labelsize=10.5)
    cbar.outline.set_edgecolor("black")
    cbar.outline.set_linewidth(LINE_WIDTH)
    fig.tight_layout()
    print(f"  {len(perfect)} perfect combinations, mean macro-F1 {true.macro_f1.mean():.3f}")
    save(fig, "si_macro_f1_heatmap", pdf_dpi=600, bbox_inches="tight", facecolor="white")


def label_test_axis(ax):
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(LINE_WIDTH)
        spine.set_color(EDGE)
    ax.tick_params(color=EDGE, labelcolor=TEXT, width=1.0)


def label_test(scores):
    maxima = assignment_maxima(scores)
    observed = float(maxima.loc[maxima.assignment == TRUE_ASSIGNMENT, "max_macro_f1"].iloc[0])
    null = maxima.loc[maxima.assignment != TRUE_ASSIGNMENT, "max_macro_f1"].to_numpy(float)
    reached = int(np.sum(null >= observed - 1e-12))
    p = (reached + 1) / len(maxima)
    print(f"  {reached} of {len(null)} other assignments reach the observed {observed:.3f}; p = {p:.2f}; "
          f"null mean {null.mean():.3f}")
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 600, "font.family": "Arial", "font.sans-serif": ["Arial"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 19, "axes.labelsize": 21,
                         "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 14, "axes.grid": False,
                         "font.weight": "normal", "axes.spines.top": True, "axes.spines.right": True})

    # b: empirical cumulative distribution
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    values = np.sort(null)
    ax.step(np.concatenate([[0.0], values]), np.concatenate([[0.0], np.arange(1, len(values) + 1) / len(values)]),
            where="post", color=SET_COLOR, linewidth=2.3,
            label=f"{SET_LABEL} (p = {p:.2f}, {reached}/{len(null)} reached)")
    ax.scatter([observed], [np.mean(null <= observed)], color=SET_COLOR, edgecolor=EDGE, linewidth=LINE_WIDTH, s=78,
               zorder=3)
    ax.axvline(observed, color=TEXT, linewidth=2.0, label=f"Observed F1 = {observed:.3f}")
    ax.set_xlim(0, 1.04)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("Best macro-F1 of the 81 recipes")
    ax.set_ylabel("Empirical cumulative probability")
    label_test_axis(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.96, bottom=0.34)
    save(fig, "si_label_test_ecdf", png_dpi=None, pdf_dpi=None, bbox_inches="tight")

    # c: histogram
    fig, ax = plt.subplots(figsize=(8.2, 7.6))
    bins = np.linspace(0, 1.0, 26)
    counts, _ = np.histogram(null, bins=bins)
    keep = counts > 0
    ax.bar(bins[:-1][keep], (counts / len(null))[keep], width=bins[1] - bins[0], align="edge",
           color=to_rgba(SET_COLOR, 0.42), edgecolor=EDGE, linewidth=1.3, label=SET_LABEL)
    ax.axvline(observed, color=TEXT, linewidth=2.2, label=f"Observed F1 = {observed:.3f}")
    ax.axvline(null.mean(), color=SET_COLOR, linestyle="--", linewidth=2.0,
               label=f"Expanded null mean = {null.mean():.3f}")
    ax.set_xlabel("Best macro-F1 of the 81 recipes\nunder relabeled rats")
    ax.set_ylabel("Fraction of relabelings")
    ax.set_xlim(0, 1.04)
    ax.set_ylim(0, 0.55)
    label_test_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(SET_LABEL)] + [i for i, label in enumerate(labels) if label != SET_LABEL]   # bars first
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.27), ncol=1, frameon=False)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.96, bottom=0.34)
    save(fig, "si_label_test_null", png_dpi=None, pdf_dpi=None, bbox_inches="tight")


def classification():
    """Macro-F1 of the 81 combinations and the exact label test of the GTT classification.

    a  macro-F1 of each selector (rows) and classifier (columns) with the true labels; the 28 combinations that
       classified all six rats correctly are outlined and printed in bold
    b  empirical cumulative distribution of the best macro-F1 of the 81 combinations under the 19 label assignments
       other than the true one; the circle marks the observed value
    c  histogram of the same 19 values, with their mean (dashed) and the observed value (solid)
    p counts the true assignment too: 4 of the 20 assignments reach the observed value (p = 0.20)."""
    scores = pd.read_csv(SCORES, float_precision="round_trip")
    heatmap(scores)
    label_test(scores)


# ---- features selected by the perfect combinations ----

N_FITS, N_COMBINATIONS, TOTAL_WIDTH = 168, 28, 1.75     # 28 perfect combinations x 6 folds; inches: total column
FEATURE_LABELS = {
    "c_peptide_pulsatility_index": "C-peptide pulsatility index",
    "c_peptide_response_cv_pct": "C-peptide response CV",
    "c_peptide_first_phase_dominance": "C-peptide first-phase dominance / phase ratio",
    "insulin_trend_r_squared": "Insulin trend R² / significance",
    "c_peptide_peak_fold_change": "C-peptide fold change",
    "insulin_glucose_corr_r": "Insulin–glucose correlation",
    "insulin_peak_fold_change": "Insulin fold change",
    "disposition_relative_si": "Disposition index (relative)",
    "insulin_incremental_auc_pM_min": "Insulin incremental AUC",
    "c_peptide_glucose_corr_r": "C-peptide–glucose correlation",
    "glucose_at_0min_mM": "Glucose at 0 min",
    "baseline_insulin_mean_pM": "Insulin baseline mean",
}
COLORBAR_GAP, COLORBAR_WIDTH, RIGHT_MARGIN = 0.24, 0.22, 1.25
COUNT_CMAP = LinearSegmentedColormap.from_list("count_blue", ["#f7fbff", "#d8e9f5", "#a8cae2", "#5f98c3", "#1f4f7a"])
Z_CMAP = LinearSegmentedColormap.from_list("pastel_blue_red", ["#7FA8D6", "#F7F7F7", "#C96464"])
Z_LIMIT = 2.2


def top_features():
    """The 12 features selected most often by the perfect combinations, equivalent features merged
    (src/summarize.py)."""
    scores = pd.read_csv(SCORES)
    selected = pd.read_csv(CLASSIFICATION / "selected_features_true_labels.csv")
    perfect = scores[scores.true_labels & (scores.macro_f1 == 1)]
    if len(selected.merge(perfect[["selector", "classifier"]])) != N_FITS:
        raise ValueError(f"expected {N_FITS} fits of the perfect combinations")
    return merged_recurrence(scores, selected)


def zscores(features):
    X = pd.read_csv(FEATURES / "gtt_X.csv")
    X.index = pd.read_csv(FEATURES / "gtt_meta.csv").animal_id
    six = X.loc[LZ + ZDF, features].astype(float)
    return (six - six.mean()) / six.std(ddof=0)


def count_cells(ax, counts, denominator, white_from, x_labels):
    """Heatmap of counts out of denominator, each cell labelled 'count/denominator' (blank when 0)."""
    image = ax.imshow(counts, cmap=COUNT_CMAP, vmin=0, vmax=denominator, aspect="auto")
    style_table_axis(ax)
    ax.tick_params(axis="both", length=0, pad=8)
    ax.set_xticks(range(counts.shape[1]), labels=x_labels)
    for y in range(counts.shape[0]):
        for x in range(counts.shape[1]):
            if counts[y, x]:
                ax.text(x, y, f"{counts[y, x]}/{denominator}", ha="center", va="center", fontfamily="Arial",
                        fontsize=FONT_SIZE, color="white" if counts[y, x] >= white_from else "black")
    return image


def colourbar(fig, image, cax, ticks, label):
    cbar = fig.colorbar(image, cax=cax, ticks=ticks)
    cbar.set_label(label, fontsize=FONT_SIZE, fontfamily="Arial", color="black", labelpad=14)
    cbar.ax.tick_params(labelsize=FONT_SIZE, length=0, pad=7, labelcolor="black")
    cbar.outline.set_edgecolor("black")
    cbar.outline.set_linewidth(BORDER)
    return cbar


def group_header(ax, texts):
    """LZ and ZDF above their three columns."""
    for start, end, name in ((0, 2, "LZ"), (3, 5, "ZDF")):
        ax.plot([start - 0.38, end + 0.38], [-0.78, -0.78], color="black", lw=2.0, clip_on=False, solid_capstyle="butt")
        texts.append(ax.text((start + end) / 2, -0.95, name, ha="center", va="bottom", fontsize=FONT_SIZE,
                             fontfamily="Arial", clip_on=False))


def feature_recurrence():
    """The features selected by the 28 perfect combinations, by held-out rat.

    Each cell: the number of the 28 perfect combinations that selected the feature in the fold where that rat was
    held out (blank when none); right, the total over the 168 held-out fits. Rows: the 12 most often selected
    features, equivalent features merged (src/summarize.py); the first six are main-text Fig. 4h."""
    plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial"], "pdf.fonttype": 42, "ps.fonttype": 42})
    top = top_features()
    labels = [FEATURE_LABELS[f] for f in top.feature]
    n = len(labels)

    # frame, inches: labels | 6 held-out rats | total | colour bar
    left = label_margin(labels)
    plot_w, plot_h, bottom = 1.2 * 6, ROW_HEIGHT * n, 1.0
    x_total = left + plot_w + 0.12
    cbar_left = x_total + TOTAL_WIDTH + COLORBAR_GAP
    width = cbar_left + COLORBAR_WIDTH + RIGHT_MARGIN + 0.35
    height = bottom + plot_h + 1.0
    fig = plt.figure(figsize=(width, height))
    axis = lambda x, w: fig.add_axes([x / width, bottom / height, w / width, plot_h / height])   # noqa: E731
    ax, tax, cax = axis(left, plot_w), axis(x_total, TOTAL_WIDTH), axis(cbar_left, COLORBAR_WIDTH)

    image = count_cells(ax, top[LZ + ZDF].to_numpy(int), N_COMBINATIONS, int(np.ceil(N_COMBINATIONS * 4 / 6)),
                        ["R1", "R2", "R3"] * 2)
    ax.set_yticks(range(n), labels=labels)
    ax.axvline(2.5, color="black", lw=BORDER, zorder=3)
    texts = []
    group_header(ax, texts)
    texts.append(ax.text(2.5, n - 0.5 + 1.15, "Held-out rat (LOO fold)", ha="center", va="top", fontsize=FONT_SIZE,
                         fontfamily="Arial", clip_on=False))
    ax.set_ylim(n - 0.5, -0.5)
    tax.set_xlim(0, 1)
    tax.set_ylim(n - 0.5, -0.5)
    tax.axis("off")
    for y, total in enumerate(top.fits):
        tax.text(0.08, y, f"{total}/{N_FITS}", ha="left", va="center", fontsize=FONT_SIZE, fontfamily="Arial")
    texts.append(tax.text(0.08, -0.95, "Total", ha="left", va="bottom", fontsize=FONT_SIZE, fontfamily="Arial",
                          clip_on=False))
    colourbar(fig, image, cax, [0, 7, 14, 21, 28], "Recipes selecting (of 28)")
    save(fig, "si_feature_recurrence_by_rat", png_dpi=300, pdf_dpi=600, bbox_inches="tight",
         bbox_extra_artists=fig.get_default_bbox_extra_artists() + texts)

def feature_zscores():
    """The values of the same 12 features in each rat, as z-scores across the six rats."""
    plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial"], "pdf.fonttype": 42, "ps.fonttype": 42})
    top = top_features()
    labels = [FEATURE_LABELS[f] for f in top.feature]
    values = zscores(list(top.feature)).T.to_numpy()
    n = len(labels)

    # frame, inches: labels | z heatmap | colour bar
    left = label_margin(labels)
    z_w, plot_h, bottom = 1.2 * 6, ROW_HEIGHT * n, 1.25
    width = left + z_w + COLORBAR_GAP + COLORBAR_WIDTH + RIGHT_MARGIN
    height = bottom + plot_h + 1.05
    fig = plt.figure(figsize=(width, height))
    axis = lambda x, w: fig.add_axes([x / width, bottom / height, w / width, plot_h / height])  # noqa: E731
    zax, zcax = axis(left, z_w), axis(left + z_w + COLORBAR_GAP, COLORBAR_WIDTH)

    zimage = zax.imshow(values, cmap=Z_CMAP, norm=Normalize(-Z_LIMIT, Z_LIMIT), aspect="auto")
    style_table_axis(zax)
    zax.tick_params(axis="both", length=0, pad=8)
    zax.set_xticks(range(6), labels=["R1", "R2", "R3"] * 2)
    zax.set_yticks(range(n), labels=labels)
    for y in range(n):
        for x in range(6):
            zax.text(x, y, f"{values[y, x]:.1f}".replace("-", "−"), ha="center", va="center", fontsize=FONT_SIZE,
                     fontfamily="Arial", color="black")
    zax.axvline(2.5, color="black", lw=BORDER, zorder=3)
    texts = []
    group_header(zax, texts)
    zax.set_ylim(n - 0.5, -0.5)
    cbar = fig.colorbar(zimage, cax=zcax, ticks=[-2, -1, 0, 1, 2])
    cbar.ax.set_yticklabels(["−2", "−1", "0", "1", "2"])
    cbar.set_label("Feature z-score", fontsize=FONT_SIZE, fontfamily="Arial", labelpad=14)
    cbar.ax.tick_params(labelsize=FONT_SIZE, length=0, pad=7)
    cbar.outline.set_linewidth(BORDER)
    for label, row in zip(labels, values):
        print(f"  {label:45s} " + " ".join(f"{v:5.1f}" for v in row))
    save(fig, "si_feature_zscores", png_dpi=300, pdf_dpi=600, bbox_inches="tight",
         bbox_extra_artists=fig.get_default_bbox_extra_artists() + texts)


# ---- principal component analysis ----

GROUP_COLORS = {"LZ": "#607D8B", "ZDF": "#8A4F4A"}
# label, offset (points), ha, va: inside the frame and clear of the symbols
PCA_LABELS = {"Rat1": ("LZ R1", (-40, 12), "left", "bottom"), "Rat2": ("LZ R2", (0, 14), "center", "bottom"),
          "Rat3": ("LZ R3", (12, -6), "left", "top"), "Rat7": ("ZDF R1", (10, -12), "left", "top"),
          "Rat8": ("ZDF R2", (-6, 14), "center", "bottom"), "Rat9": ("ZDF R3", (-12, 12), "right", "bottom")}
WIDTH_PT, HEIGHT_PT, FRAME_PT = 430.0, 493.302490234375, 410.2200012207031


def principal_components():
    z = standardized_features(RATS)           # the same matrix as the silhouette scores of src/pca_silhouette.py
    pca = PCA(n_components=2, svd_solver="full").fit(z)
    return pca.transform(z), pca.explained_variance_ratio_


def clip_rectangle(rectangle, coefficients, intercept, direction):
    """The part of the plot rectangle on one side of the line coefficients . x + intercept = 0."""
    polygon = []
    for previous, current in zip(rectangle, np.roll(rectangle, -1, axis=0)):
        before = direction * (previous @ coefficients + intercept)
        after = direction * (current @ coefficients + intercept)
        if (before >= 0) != (after >= 0):
            polygon.append(previous + before / (before - after) * (current - previous))
        if after >= 0:
            polygon.append(current)
    return np.asarray(polygon)


def feature_pca():
    """Principal component analysis of the 181 features of the six LZ and ZDF rats.

    The PCA uses no labels: missing values are set to the feature median of the six rats and every feature is
    standardized (mean 0, SD 1 across the six rats); src/pca_silhouette.py scores the ten 3-vs-3 splits of this matrix.
    The dashed line and the shaded regions show a shrinkage
    linear discriminant analysis fitted to the two principal components of these six rats with their labels, an
    in-sample illustration, not the boundary of the cross-validated classifiers."""
    coords, variance = principal_components()
    groups = ["LZ"] * 3 + ["ZDF"] * 3
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]).fit(coords, [0, 0, 0, 1, 1, 1])
    coefficients, intercept = lda.coef_[0], float(lda.intercept_[0])
    print(f"  PC1 {variance[0]:.1%}, PC2 {variance[1]:.1%}; LDA boundary {coefficients[0]:.4f} PC1 "
          f"{coefficients[1]:+.4f} PC2 {intercept:+.2g} = 0")

    plt.rcParams.update({"font.family": "Arial", "font.sans-serif": ["Arial"], "font.size": 28, "axes.labelsize": 28,
                         "xtick.labelsize": 24, "ytick.labelsize": 24, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.grid": False})
    left_pt, right_pt, top_pt = 94.0, 10.0, 5.0
    bottom_pt = HEIGHT_PT - top_pt - FRAME_PT
    fig = plt.figure(figsize=(WIDTH_PT / 72, HEIGHT_PT / 72))
    ax = fig.add_axes([left_pt / WIDTH_PT, bottom_pt / HEIGHT_PT, (WIDTH_PT - left_pt - right_pt) / WIDTH_PT,
                       FRAME_PT / HEIGHT_PT])
    margin = np.maximum(0.24 * np.ptp(coords, axis=0), 0.1)
    lo, hi = coords.min(axis=0) - margin, coords.max(axis=0) + margin
    rectangle = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    line_points = []
    for group, direction in (("LZ", -1), ("ZDF", 1)):
        polygon = clip_rectangle(rectangle, coefficients, intercept, direction)
        ax.fill(polygon[:, 0], polygon[:, 1], facecolor=0.15 * np.asarray(to_rgb(GROUP_COLORS[group])) + 0.85,
                edgecolor="none", zorder=0)
        line_points.extend(p for p in polygon if abs(p @ coefficients + intercept) < 1e-10)
    line = np.unique(np.round(line_points, 12), axis=0)
    ax.plot(line[:, 0], line[:, 1], color="#333333", linewidth=2.4, linestyle=(0, (5, 3)), zorder=2)
    for rat, group, (x, y) in zip(RATS, groups, coords):
        ax.scatter([x], [y], s=230, marker=MARKERS[rat], facecolor=GROUP_COLORS[group], edgecolor="white",
                   linewidth=1.4, zorder=4)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xticks([-10, 0, 10, 20])
    ax.set_yticks([-10, -5, 0, 5, 10])
    ax.set_xlabel(f"PC1 ({variance[0]:.1%})", labelpad=10)
    ax.set_ylabel(f"PC2 ({variance[1]:.1%})", labelpad=8)
    ax.tick_params(direction="out", length=8, width=BORDER, pad=6, colors="black", top=False, right=False)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(BORDER)
    for rat, point in zip(RATS, coords):
        text, offset, ha, va = PCA_LABELS[rat]
        ax.annotate(text, point, xytext=offset, textcoords="offset points", ha=ha, va=va, fontsize=22, color="black",
                    zorder=5)
    save(fig, "si_feature_pca", bbox_inches=None, facecolor="white")


def main():
    for draw in (classification, feature_recurrence, feature_zscores, feature_pca):
        with plt.rc_context():          # every figure starts from the default settings
            draw()


if __name__ == "__main__":
    main()
