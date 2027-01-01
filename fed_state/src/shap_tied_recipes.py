#!/usr/bin/env python3
"""Fold-specific SHAP values and measurement-group shares of the three fed-state recipes tied at the best macro-F1
(0.886): mRMR + LogReg_L2, mRMR + SVM_linear and mRMR + KNN (SI Table S10).

As in src/shap_values.py, the classifier of each outer fold is refitted on the eight training rats with the features
that mRMR selected in that fold for that recipe, read from the saved selected_features file, and Kernel SHAP explains
the held-out rat with the eight training rats of the fold as the background. With three or five features, Kernel SHAP
evaluates every subset of them, so the values are exact Shapley values. Each recipe is explained on the class
probabilities of src/predictive_confidence.py (SI Fig. S15 e; Platt-scaled probabilities for SVM_linear). SVM_linear
is also explained on its one-vs-rest decision function, the output from which nested_cv.py takes its predictions.
The script checks, for every rat, that the probabilities equal data/classification/confidence_by_rat.csv, that the
base value plus the attributions equals the explained output of the true class, and that the LogReg_L2 values equal
data/shap/shap_values.csv.

Each feature belongs to one measurement group of SI Table S9 (SHAP_GROUP in ../phenotyping/figures/fig4.py):
A reference glucose, B hormone levels, C hormone dynamics. A group's share is its part of the absolute SHAP values
toward the true class: for each phenotype, the mean of the shares of its three rats (a group without a selected
feature counts as 0); for all rats, the pooled values of the nine rats.

Input   data/features/fedstate_X.csv, fedstate_y.csv, fedstate_meta.csv
        data/classification/selected_features.csv, confidence_by_rat.csv; data/shap/shap_values.csv
        ../phenotyping/figures/fig4.py (measurement groups)
Output  shap_tied_recipes.csv               SHAP value toward the true class of every selected feature, per
                                            explained output and rat
        shap_group_shares_tied_recipes.csv  share (%) of each measurement group, per explained output (SI Table S10)

The outputs are compared with data/shap/.

    python src/shap_tied_recipes.py [--output-dir DIR]
"""
from __future__ import annotations

import argparse
import ast
import filecmp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import nested_cv as cv  # noqa: E402
from predictive_confidence import make_probability_classifier  # noqa: E402

FEATURES = ROOT / "data" / "features"
SELECTED = ROOT / "data" / "classification" / "selected_features.csv"
CONFIDENCE = ROOT / "data" / "classification" / "confidence_by_rat.csv"
LR_SHAP = ROOT / "data" / "shap" / "shap_values.csv"
DEFAULT_OUTPUT = ROOT / "outputs" / "shap"
REFERENCE_DIR = ROOT / "data" / "shap"
FIG4 = ROOT.parent / "phenotyping" / "figures" / "fig4.py"
CLASS_ORDER = ["healthy", "pre-diabetic", "diabetic"]
GROUPS = ["A", "B", "C"]
EXPLANATIONS = [("LogReg_L2", "probability"), ("SVM_linear", "probability"),
                ("SVM_linear", "decision_function"), ("KNN", "probability")]


def measurement_groups() -> dict[str, str]:
    """The SHAP_GROUP dictionary of phenotyping/figures/fig4.py (SI Table S9), read from the source file without
    importing the figure module."""
    for node in ast.parse(FIG4.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SHAP_GROUP" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"SHAP_GROUP not found in {FIG4}")


def round_to_100(values):
    """Rounded to 0.1 by largest remainders, so the shares add up to exactly 100.0 (as in fig4.py)."""
    tenths = [v * 10 for v in values]
    floors = [int(t) for t in tenths]
    order = sorted(range(len(values)), key=lambda i: tenths[i] - floors[i], reverse=True)
    for i in order[: round(sum(tenths)) - sum(floors)]:
        floors[i] += 1
    return [f / 10 for f in floors]


def compute_shap() -> pd.DataFrame:
    """SHAP value toward the true class of every selected feature, for each explanation and held-out rat."""
    x = pd.read_csv(FEATURES / "fedstate_X.csv")
    y = pd.read_csv(FEATURES / "fedstate_y.csv").iloc[:, 0].to_numpy()
    meta = pd.read_csv(FEATURES / "fedstate_meta.csv")
    selected = pd.read_csv(SELECTED)
    confidence = pd.read_csv(CONFIDENCE)

    rows: list[dict] = []
    for classifier, output in EXPLANATIONS:
        recipe = selected[(selected["selector"] == "mrmr") & (selected["classifier"] == classifier)]
        saved = confidence[(confidence["selector"] == "mrmr") & (confidence["classifier"] == classifier)]
        for fold in range(1, len(x) + 1):
            test_index = fold - 1
            train_index = [i for i in range(len(x)) if i != test_index]
            features = recipe.loc[recipe["fold"] == fold, "feature"].tolist()
            if not features:
                raise ValueError(f"{classifier}, fold {fold}: no selected mRMR features")

            scaler = StandardScaler()
            x_train = scaler.fit_transform(x.iloc[train_index][features].to_numpy(dtype=float))
            x_test = scaler.transform(x.iloc[[test_index]][features].to_numpy(dtype=float))
            if output == "probability":
                model = make_probability_classifier(classifier).fit(x_train, y[train_index])
                function = model.predict_proba
                probabilities = dict(zip(model.classes_, function(x_test)[0]))
                row = saved[saved["fold"] == fold].iloc[0]
                if not all(np.isclose(probabilities[c], row["p_" + c.replace("-", "_")], atol=1e-12) for c in CLASS_ORDER):
                    raise RuntimeError(f"{classifier}, fold {fold}: probabilities differ from {CONFIDENCE.name}")
            else:
                model = cv.get_classifier(classifier).fit(x_train, y[train_index])
                function = model.decision_function

            explanation = shap.KernelExplainer(function, x_train)(x_test)   
            values = np.asarray(explanation.values)[0]
            base_values = np.asarray(explanation.base_values)[0]
            true_label = str(y[test_index])
            k = list(model.classes_).index(true_label)
            if not np.isclose(base_values[k] + values[:, k].sum(), function(x_test)[0, k], atol=1e-8):
                raise RuntimeError(f"{classifier} ({output}), fold {fold}: SHAP additivity failed")

            for j, feature in enumerate(features):
                rows.append({"classifier": classifier, "explained_output": output, "fold": fold,
                             "animal_id": str(meta.iloc[test_index]["animal_id"]), "true_label": true_label,
                             "pred_label": str(model.predict(x_test)[0]), "feature": feature,
                             "shap_value": float(values[j, k])})
    return pd.DataFrame(rows)


def check_logreg(values: pd.DataFrame) -> None:
    """The LogReg_L2 values must equal the true-class rows of data/shap/shap_values.csv."""
    reference = pd.read_csv(LR_SHAP)
    reference = reference[reference["class"] == reference["true_label"]].set_index(["animal_id", "feature"])
    lr = values[values["classifier"] == "LogReg_L2"].set_index(["animal_id", "feature"])
    if not np.allclose(lr["shap_value"], reference.loc[lr.index, "shap_value"], rtol=1e-9, atol=1e-12):
        raise RuntimeError(f"the LogReg_L2 values differ from {LR_SHAP.relative_to(ROOT)}")


def group_shares(values: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """Share (%) of each measurement group in the absolute true-class SHAP values: mean of the three rats of each
    phenotype, and pooled over all nine rats."""
    missing = sorted(set(values["feature"]) - set(groups))
    if missing:
        raise ValueError(f"features without a measurement group: {missing}")
    values = values.assign(group=values["feature"].map(groups), magnitude=values["shap_value"].abs())
    rows = []
    for (classifier, output), part in values.groupby(["classifier", "explained_output"], sort=False):
        per_rat = part.pivot_table(index="animal_id", columns="group", values="magnitude", aggfunc="sum")
        per_rat = per_rat.reindex(columns=GROUPS).fillna(0)
        per_rat = per_rat.div(per_rat.sum(axis=1), axis=0) * 100
        labels = part.groupby("animal_id")["true_label"].first()
        for label in CLASS_ORDER:
            mean = per_rat[labels.reindex(per_rat.index) == label].mean()
            rows.append({"classifier": classifier, "explained_output": output, "rats": label,
                         **{f"share_{g}": mean[g] for g in GROUPS}})
        pooled = part.groupby("group")["magnitude"].sum().reindex(GROUPS).fillna(0)
        pooled = pooled / pooled.sum() * 100
        rows.append({"classifier": classifier, "explained_output": output, "rats": "all (pooled)",
                     **{f"share_{g}": pooled[g] for g in GROUPS}})
    return pd.DataFrame(rows)


def print_table(shares: pd.DataFrame) -> None:
    """The shares rounded to 0.1 so that each row adds up to 100, as in SI Table S10."""
    print("\nMeasurement-group shares (%) of |SHAP| toward the true class (A glucose, B levels, C dynamics):")
    print(f"  {'classifier':<11}{'explained output':<19}{'rats':<14}{'A':>6}{'B':>6}{'C':>6}")
    for _, row in shares.iterrows():
        a, b, c = round_to_100([row[f"share_{g}"] for g in GROUPS])
        print(f"  {row['classifier']:<11}{row['explained_output']:<19}{row['rats']:<14}{a:6.1f}{b:6.1f}{c:6.1f}")


def compare_with_reference(output_dir: Path) -> None:
    """Report whether each output file matches its copy in data/shap/."""
    print(f"\nComparison with {REFERENCE_DIR.relative_to(ROOT)}/:")
    for name in ("shap_tied_recipes.csv", "shap_group_shares_tied_recipes.csv"):
        new, ref = output_dir / name, REFERENCE_DIR / name
        if filecmp.cmp(new, ref, shallow=False):
            result = "identical"
        else:
            a, b = pd.read_csv(new), pd.read_csv(ref)
            num = a.select_dtypes("number").columns
            same = (a.shape == b.shape and a.columns.equals(b.columns)
                    and a.drop(columns=num).equals(b.drop(columns=num))
                    and np.allclose(a[num], b[num], rtol=1e-9, atol=1e-12, equal_nan=True))
            result = "equal within rounding" if same else "DIFFERENT"
        print(f"  {name}: {result}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT), help="folder for the two output CSVs")
    args = parser.parse_args()

    values = compute_shap()
    check_logreg(values)
    shares = group_shares(values, measurement_groups())

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    values.to_csv(output_dir / "shap_tied_recipes.csv", index=False)
    shares.to_csv(output_dir / "shap_group_shares_tied_recipes.csv", index=False)
    print(output_dir / "shap_tied_recipes.csv")
    print(output_dir / "shap_group_shares_tied_recipes.csv")
    print_table(shares)
    compare_with_reference(output_dir)


if __name__ == "__main__":
    main()
