#!/usr/bin/env python3
"""Dependence of the fed-state classification on the order of the feature columns (Supplementary Information,
Section S10.7 and Table S11).

The mRMR selector estimates mutual information with scikit-learn, which adds a very small random noise to each
feature. The seed of the noise is fixed, but the noise is drawn column by column, so each feature receives a
different noise when the columns are reordered. With seven or eight rats per fold this can change the selected
features. The three recipes tied at the best macro-F1 (mRMR with LogReg_L2, SVM_linear and
KNN) are therefore rerun through the complete nested cross-validation in 21 column orders:

  order 0        the column order of data/features/fedstate_X.csv, used in the paper
  orders 1-20    X.sample(frac=1, axis=1, random_state=order)

with the same 160 candidate features and labels. The mRMR fits are memoized by their exact inputs (mrmr_cache.py), so the three recipes share them; this does not change
any result.

Input   data/features/fedstate_X.csv, fedstate_y.csv, fedstate_meta.csv
        data/permutation/per_draw_<recipe>.csv (95th percentiles of the null distributions)
Output  checkpoints/ (one JSON per order), fingerprint.txt
        per_fold_details.csv   held-out prediction and selected features of every fold
        runs.csv               macro-F1 and misclassified rats of every run
        summary.csv            per recipe: order 0, and the 20 random orders (Table S11)

    python src/column_order.py [--workers 4] [--output-dir DIR]
    python src/column_order.py --orders 0,1     # spot check of single runs

The full analysis computes the 21 orders, each with the three recipes (about 5 min with 7 workers). An interrupted run resumes from its checkpoints when it is started again with the same --output-dir. The
results are compared with data/column_order/; a spot check compares only the requested runs.
"""
import run_permutation_test as permutation   
import argparse
import contextlib
import hashlib
import io
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "column_order"
REFERENCE_DIR = ROOT / "data" / "column_order"
SELECTOR = "mrmr"
CLASSIFIERS = ("LogReg_L2", "SVM_linear", "KNN")
ORDERS = range(21)
KEYS = ["classifier", "column_order"]


def feature_matrix(order):
    """The 160 candidate features in the given column order."""
    X, y, rats = permutation.load_data()
    if order:
        X = X.sample(frac=1, axis=1, random_state=order)
    return X, y, rats


def compute(order):
    """Nested cross-validation of the three recipes for one column order."""
    engine = permutation.engine()
    X, y, rats = feature_matrix(order)
    out = {"column_order": order, "recipes": {}}
    for classifier in CLASSIFIERS:
        pipe = engine.NestedCVPipeline(SELECTOR, classifier, engine.Config.K_GRID)
        with contextlib.redirect_stdout(io.StringIO()):
            result = pipe.run(X, y, list(X.columns), rats)
        out["recipes"][classifier] = {
            "macro_f1": float(result["macro_f1"]), "accuracy": float(result["accuracy"]),
            "rat_id": [str(r) for r in pipe.outer_rat_ids_], "true_label": [str(t) for t in pipe.outer_true_labels_],
            "pred_label": [str(p) for p in pipe.outer_predictions_],
            "selected_k": [int(k) for k in pipe.outer_selected_k_],
            "selected_features": [[str(f) for f in fold] for fold in pipe.outer_selected_features_]}
    return out


def check_fingerprint(out, checkpoints):
    """Stop rather than mix checkpoints computed with other inputs, code or package versions."""
    current = hashlib.sha256(permutation.fingerprint().encode() + Path(__file__).read_bytes()).hexdigest()
    path = out / "fingerprint.txt"
    if path.exists():
        if path.read_text().strip() != current:
            sys.exit(f"{out} holds checkpoints of other inputs, code or package versions; use a new --output-dir")
    elif any(checkpoints.glob("*.json")):
        sys.exit(f"{out} holds checkpoints without a fingerprint; use a new --output-dir")
    else:
        path.write_text(current + "\n")


def tables(results):
    """One row per held-out rat (per_fold_details) and one row per run (runs)."""
    folds, runs = [], []
    for res in results:
        for classifier, r in res["recipes"].items():
            key = {"classifier": classifier, "column_order": res["column_order"]}
            for i, rat in enumerate(r["rat_id"]):
                folds.append({**key, "fold": i + 1, "rat_id": rat, "true_label": r["true_label"][i],
                              "pred_label": r["pred_label"][i], "correct": r["true_label"][i] == r["pred_label"][i],
                              "selected_k": r["selected_k"][i],
                              "selected_features": "; ".join(r["selected_features"][i])})
            wrong = [rat for rat, t, p in zip(r["rat_id"], r["true_label"], r["pred_label"]) if t != p]
            runs.append({**key, "macro_f1": r["macro_f1"],
                         "accuracy": r["accuracy"], "n_misclassified": len(wrong), "misclassified": " ".join(wrong)})
    def ordered(rows, extra):
        d = pd.DataFrame(rows)
        rank = {"classifier": list(CLASSIFIERS)}
        return d.sort_values(KEYS + extra, key=lambda c: c.map(rank[c.name].index) if c.name in rank else c,
                             ignore_index=True)
    return ordered(folds, ["fold"]), ordered(runs, [])


def summarize(folds, runs):
    """Order 0 and the distribution over the 20 random orders, per recipe (Table S11)."""
    rows = []
    best = runs.macro_f1[runs.column_order == 0].max()      
    for classifier, d in runs.groupby("classifier", sort=False):
        random = d[d.column_order > 0]
        f1 = random.macro_f1
        f = folds[(folds.classifier == classifier) & (folds.column_order > 0)]
        null = REFERENCE_DIR.parent / "permutation" / f"per_draw_{classifier}.csv"
        above = np.nan                                      
        if null.exists():
            above = int((f1 > np.percentile(permutation.read_reference(null).macro_f1, 95)).sum())
        rows.append({"classifier": classifier,
                     "macro_f1_order_0": d.macro_f1[d.column_order == 0].iloc[0], "random_orders": len(random),
                     "median": f1.median(), "q25": f1.quantile(0.25), "q75": f1.quantile(0.75), "min": f1.min(),
                     "max": f1.max(), "runs_at_best": int(np.isclose(f1, best).sum()),
                     "runs_above_null_p95": above,
                     "misclassified_median": random.n_misclassified.median(),
                     "misclassified_min": random.n_misclassified.min(),
                     "misclassified_max": random.n_misclassified.max(),
                     **{f"misclassified_{rat}": int((~f.correct[f.rat_id == rat]).sum()) for rat in f.rat_id.unique()}})
    return pd.DataFrame(rows).astype({"runs_above_null_p95": "Int64"})


def compare(new, name, spot_check):
    """Report whether the results match data/column_order/ (a spot check: only its runs)."""
    ref = permutation.read_reference(REFERENCE_DIR / name)
    if spot_check:
        ref = ref.merge(new[KEYS].drop_duplicates(), on=KEYS)
    buffer = io.StringIO(new.to_csv(index=False))            
    same = pd.read_csv(buffer, float_precision="round_trip").equals(ref)
    print(f'  {name}: {"identical" if same else "DIFFERENT"} ({len(new)} rows)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--orders", help="comma-separated column orders, 0-20 (spot check); no summary")
    a = ap.parse_args()
    orders = [int(o) for o in a.orders.split(",")] if a.orders else list(ORDERS)
    if not set(orders) <= set(ORDERS):
        ap.error("unknown column order")
    spot_check = bool(a.orders)

    out = Path(a.output_dir)
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    check_fingerprint(out, checkpoints)
    path = lambda order: checkpoints / f"order_{order:02d}.json"
    todo = [order for order in orders if not path(order).exists()]
    print(f"{len(orders)} column orders; {len(todo)} to compute with {a.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(compute, order): order for order in todo}
        for i, future in enumerate(as_completed(futures), 1):
            permutation.write_checkpoint(path(futures[future]), future.result())
            scores = "  ".join(f'{c} {r["macro_f1"]:.3f}' for c, r in future.result()["recipes"].items())
            print(f"{i}/{len(todo)}  order {futures[future]}: {scores}", flush=True)

    folds, runs = tables([json.loads(path(order).read_text()) for order in orders])
    print(f"\nComparison with {REFERENCE_DIR.relative_to(ROOT)}/:")
    results = [("per_fold_details.csv", folds), ("runs.csv", runs)]
    if not spot_check:
        results.append(("summary.csv", summarize(folds, runs)))
        for name, table in results:
            table.to_csv(out / name, index=False)
    for name, table in results:
        compare(table, name, spot_check)
    if not spot_check:
        with pd.option_context("display.width", 200):
            print("\n" + results[-1][1].round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
