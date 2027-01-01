#!/usr/bin/env python3
"""Summarize the GTT classification results.

1. True labels: the combinations that classify all six rats correctly (macro-F1 = 1) and the mean macro-F1
   of the 81 combinations.
2. Exact label test: the best macro-F1 of the 81 combinations is found for each of the 20 ways of labeling
   three of the six rats as diabetic; p is the fraction of the 20 assignments (the true one included) whose
   best macro-F1 reaches that of the true labels.
3. Feature recurrence: the number of held-out fits of the perfect combinations (6 per combination) that
   selected each feature, in total and by held-out rat; and the same with the features that carry the same
   information merged (EQUIVALENT: exact duplicates or exact transformations of each other), the 12 most often
   selected are shown in SI Fig. S29 and the first six in main-text Fig. 4h.

Input   scores_by_assignment.csv, selected_features_true_labels.csv   (default: data/classification/, the
                                                                       reported run)
Output  assignment_maxima.csv                   best macro-F1 and number of perfect combinations of each assignment
        feature_recurrence_perfect.csv          feature recurrence among the held-out fits of the perfect combinations
        feature_recurrence_perfect_merged.csv   the same, equivalent features merged (12 most often selected)

    python src/summarize.py [--results DIR] [--output-dir DIR]
"""
import argparse
from pathlib import Path

import pandas as pd

from nested_cv import ASSIGNMENTS, CLASSIFIERS, SCORED, SELECTORS, TRUE_ASSIGNMENT

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "data" / "classification"
DEFAULT_OUTPUT = ROOT / "outputs" / "classification" / "reported"
EQUIVALENT = []
for _h in ("insulin", "c_peptide", "glucagon"):
    EQUIVALENT += [[f"{_h}_peak_magnitude_pM", f"{_h}_response_max_pM"],                    # identical
                   [f"{_h}_peak_time_min", f"{_h}_rise_time_min", f"{_h}_decay_time_min"],  # rise = peak; decay = T - peak
                   [f"{_h}_auc_total_pM_min", f"{_h}_time_weighted_mean_pM"],               # mean = AUC / T
                   [f"{_h}_trend_r_squared", f"{_h}_trend_p_value"]]                        # p = f(R², n = 24)
EQUIVALENT += [[f"{_h}_first_phase_dominance", f"{_h}_first_second_ratio"] for _h in ("insulin", "c_peptide")]
EQUIVALENT += [["baseline_glucagon_mean_pM", "glucagon_fasting_ref_pM"],
               ["glucagon_nadir_pM", "glucagon_response_min_pM"]]


def true_label_scores(scores):
    """The 81 combinations with the true labels, in selector and classifier order."""
    true = scores[scores.assignment == TRUE_ASSIGNMENT].copy()
    true["order"] = true.selector.map(SELECTORS.index) * len(CLASSIFIERS) + true.classifier.map(CLASSIFIERS.index)
    return true.sort_values("order").drop(columns="order").reset_index(drop=True)


def assignment_maxima(scores):
    """Best macro-F1 and number of perfect combinations for each label assignment."""
    return (scores.assign(perfect=scores.macro_f1 == 1)
            .groupby("assignment")
            .agg(diabetic_rats=("diabetic_rats", "first"), true_labels=("true_labels", "first"),
                 max_macro_f1=("macro_f1", "max"), perfect_combinations=("perfect", "sum"))
            .reset_index())


def label_test(maxima):
    """Exact p-value and the assignments whose best macro-F1 reaches that of the true labels."""
    observed = maxima.loc[maxima.assignment == TRUE_ASSIGNMENT, "max_macro_f1"].iloc[0]
    reaching = maxima[maxima.max_macro_f1 >= observed - 1e-9]
    return len(reaching) / len(maxima), reaching.assignment.tolist()


def feature_recurrence(features, perfect):
    """Fits of the perfect combinations that selected each feature, in total and by held-out rat."""
    keep = features.merge(perfect[["selector", "classifier"]], on=["selector", "classifier"])
    rows = keep.assign(feature=keep.selected_features.str.split("|")).explode("feature")
    table = rows.pivot_table(index="feature", columns="animal_id", values="selector", aggfunc="size", fill_value=0)
    table = table.reindex(columns=list(SCORED), fill_value=0)
    table.columns = [f"held_out_{a}" for a in table.columns]
    table.insert(0, "fits", table.sum(axis=1))
    return table.reset_index().sort_values(["fits", "feature"], ascending=[False, True]).reset_index(drop=True)


def merged_recurrence(scores, features, top_n=12):
    """Fits of the perfect combinations that selected each feature, equivalent features merged: a fit counts once if
    it selected any member of a group, and the row is named after the member selected most often. The top_n rows,
    most first, in total and by held-out rat, with the number of combinations that selected the row."""
    perfect = scores[scores.true_labels & (scores.macro_f1 == 1)]
    selected = features.merge(perfect[["selector", "classifier"]])
    fits = [set(row.split("|")) for row in selected.selected_features]
    group_of = {member: tuple(group) for group in EQUIVALENT for member in group}
    rows = []
    for group in sorted({group_of.get(f, (f,)) for fit in fits for f in fit}):
        members = set(group)
        totals = {m: sum(m in fit for fit in fits) for m in group}
        hits = [members & fit for fit in fits]
        combos = {tuple(c) for c, h in zip(selected[["selector", "classifier"]].values, hits) if h}
        rows.append({"feature": max(group, key=lambda m: (totals[m], -group.index(m))),
                     "fits": sum(bool(h) for h in hits), "combinations": len(combos),
                     **{rat: sum(bool(h) for h, a in zip(hits, selected.animal_id) if a == rat) for rat in SCORED}})
    table = pd.DataFrame(rows).sort_values(["fits", "combinations", "feature"], ascending=[False, False, True])
    if len(table) > top_n and table.fits.iloc[top_n - 1] == table.fits.iloc[top_n]:
        raise ValueError(f"tie at the top-{top_n} cut")
    return table.head(top_n).reset_index(drop=True)


def summarize(results_dir, output_dir):
    results_dir, output_dir = Path(results_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(results_dir / "scores_by_assignment.csv", float_precision="round_trip")
    features = pd.read_csv(results_dir / "selected_features_true_labels.csv")

    true = true_label_scores(scores)
    perfect = true[true.macro_f1 == 1]
    print(f"True labels: {len(perfect)} of {len(true)} combinations classify all six rats correctly; "
          f"mean macro-F1 {true.macro_f1.mean():.3f}")
    recurrence = feature_recurrence(features, perfect)
    recurrence.to_csv(output_dir / "feature_recurrence_perfect.csv", index=False)
    merged_recurrence(scores, features).to_csv(output_dir / "feature_recurrence_perfect_merged.csv", index=False)
    print(f"  Most selected features ({6 * len(perfect)} held-out fits of the perfect combinations): "
          + ", ".join(f"{f} {n}" for f, n in recurrence[["feature", "fits"]].head(4).values))

    if scores.assignment.nunique() == len(ASSIGNMENTS):
        maxima = assignment_maxima(scores)
        maxima.to_csv(output_dir / "assignment_maxima.csv", index=False)
        p, reaching = label_test(maxima)
        print(f"Exact label test: {len(reaching)} of {len(maxima)} assignments reach the best macro-F1 of the true "
              f"labels (assignments {', '.join(map(str, reaching))}); p = {p:.2f}")
    else:
        print("Exact label test: needs all 20 label assignments")
    print(f"  Saved in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=str(DEFAULT_RESULTS), help="folder with the result tables")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT), help="folder for the three summary CSVs")
    args = parser.parse_args()
    summarize(args.results, args.output_dir)


if __name__ == "__main__":
    main()
