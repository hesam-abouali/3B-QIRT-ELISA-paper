#!/usr/bin/env python3
"""Dependence of the GTT classification on the order of the feature columns (Supplementary Information, Section S17).

All 81 selector-classifier combinations are rerun with the true labels and the same 181 features in 21 column orders:

  order 0        the column order of data/features/gtt_X.csv, used in the paper
  orders 1-20    X.sample(frac=1, axis=1, random_state=order)

Five selectors depend on the column order: mutual information and mRMR, because scikit-learn adds a small random
noise to the features column by column; random-forest importance, because of the random feature draws of the forest;
and Kruskal-Wallis and lasso, because equal scores are ranked by the column index (lasso gives most features a
coefficient of zero). The exact label test is not rerun.

Input   data/features/gtt_X.csv, gtt_meta.csv
Output  jobs/                    one JSON per column order and selector
        scores.csv               macro-F1, accuracy and mean k of every combination and order
        summary.csv              per order: perfect combinations (all six rats correct), in total and by selector,
                                 and the mean macro-F1 of the 81 combinations
        feature_recurrence.csv   per order: held-out fits of the perfect combinations that selected each feature
                                 (equivalent features merged as in summarize.py, named after the group's first member)
        feature_summary.csv      per feature: its share of these fits in order 0 and over the 20 random orders

    python src/column_order.py [--workers 6] [--output-dir DIR]
    python src/column_order.py --orders 0,1                      # spot check of single orders
    python src/column_order.py --orders 0,1 --selector anova     # spot check of one selector, scores only

The full analysis runs 189 jobs (21 orders x 9 selectors; about 25 min with 6 workers). The results are compared with data/column_order/, which were
computed on macOS arm64 with the versions in the README. There, order 0 gives 29 perfect combinations; the reported
run in data/classification/ (Linux x86-64) gives 28.
"""
import run_classification as rc   
import argparse
import io
import json
import multiprocessing as mp
import warnings
from pathlib import Path

import pandas as pd

import nested_cv as cv
import summarize as sm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "column_order"
REFERENCE_DIR = ROOT / "data" / "column_order"
ORDERS = range(21)
FITS = len(cv.SCORED)                       
GROUP_NAME = {member: group[0] for group in sm.EQUIVALENT for member in group}


def compute(job):
    """Nested cross-validation of one selector with its nine classifiers in one column order, true labels."""
    order, selector, jobs_dir = job
    path = Path(jobs_dir) / f"order{order:02d}" / f"assignment{cv.TRUE_ASSIGNMENT:02d}_{selector}.json"
    if path.exists():
        return job, "saved earlier"
    warnings.filterwarnings("ignore")
    X = pd.read_csv(rc.X_CSV)
    _, names, scored_pos, oz_pos = cv.load_matrix(rc.X_CSV, rc.META_CSV)
    if order:
        names = list(X.sample(frac=1, axis=1, random_state=order).columns)
    pipelines = cv.run_selector(X[names].values.astype(float), names, scored_pos, oz_pos, selector,
                                cv.assignment_labels(cv.TRUE_ASSIGNMENT))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"column_order": order, "assignment": cv.TRUE_ASSIGNMENT, "selector": selector,
                                     "pipelines": pipelines}) + "\n")
    temporary.replace(path)
    return job, "done"


def tables(jobs_dir, orders, selectors):
    """Scores of every combination and order, and the selected features of every held-out fit."""
    scores, features = [], []
    for order in orders:
        s, _, f = rc.combine(Path(jobs_dir) / f"order{order:02d}", [cv.TRUE_ASSIGNMENT], selectors)
        scores.append(s.assign(column_order=order))
        features.append(f.assign(column_order=order))
    return pd.concat(scores, ignore_index=True), pd.concat(features, ignore_index=True)


def score_table(scores):
    return scores[["column_order", "selector", "classifier", "macro_f1", "accuracy", "mean_selected_k"]]


def summary_table(scores):
    """Perfect combinations and mean macro-F1 of each column order."""
    rows = []
    for order, d in scores.groupby("column_order"):
        perfect = d[d.macro_f1 == 1]
        rows.append({"column_order": order, "perfect_combinations": len(perfect), "mean_macro_f1": d.macro_f1.mean(),
                     **{f"perfect_{s}": int((perfect.selector == s).sum()) for s in cv.SELECTORS}})
    return pd.DataFrame(rows)


def recurrence_table(scores, features):
    """Fits of the perfect combinations that selected each feature, per column order (features with none are left out)."""
    rows = []
    for order, d in scores.groupby("column_order"):
        table = sm.merged_recurrence(d, features[features.column_order == order], top_n=10 ** 6)
        fits = FITS * int((d.macro_f1 == 1).sum())
        table.insert(0, "column_order", order)
        table.insert(1, "rank", range(1, len(table) + 1))
        table["feature"] = table.feature.map(lambda f: GROUP_NAME.get(f, f))
        table.insert(4, "perfect_fits", fits)
        table.insert(5, "share", table.fits / fits)
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def feature_summary_table(recurrence):
    """Share of the fits in order 0 and over the 20 random orders (0 in an order that did not select the feature)."""
    share = recurrence.pivot_table(index="feature", columns="column_order", values="share", fill_value=0.0)
    random = share[[o for o in share.columns if o > 0]]
    ranked = recurrence[recurrence.column_order > 0].groupby("feature")["rank"]
    table = pd.DataFrame({"share_order_0": share[0], "share_median": random.median(axis=1),
                          "share_min": random.min(axis=1), "share_max": random.max(axis=1),
                          "orders_first": ranked.agg(lambda r: (r == 1).sum()),
                          "orders_in_top_5": ranked.agg(lambda r: (r <= 5).sum())})
    table = table.fillna({"orders_first": 0, "orders_in_top_5": 0}).astype({"orders_first": int, "orders_in_top_5": int})
    return table.reset_index().sort_values(["share_median", "share_order_0", "feature"],
                                           ascending=[False, False, True], ignore_index=True)


def compare(new, name, orders, selectors):
    """Report whether the results match data/column_order/ (a spot check: only its orders and selectors)."""
    read = lambda source: pd.read_csv(source, float_precision="round_trip")
    ref, new = read(REFERENCE_DIR / name), read(io.StringIO(new.to_csv(index=False)))
    if "column_order" in ref:
        ref = ref[ref.column_order.isin(orders)]
    if "selector" in ref:
        ref = ref[ref.selector.isin(selectors)]
    ref = ref.reset_index(drop=True)
    if new.equals(ref):
        result = "identical"
    elif new.shape == ref.shape:
        result = f"DIFFERENT in {int(((new != ref) & ~(new.isna() & ref.isna())).any(axis=1).sum())} rows"
    else:
        result = f"DIFFERENT ({len(ref)} rows in the reference)"
    print(f"  {name}: {result} ({len(new)} rows)")


def report(scores, summary, features):
    """The numbers of SI Section S17, over the 20 random orders."""
    random = summary[summary.column_order > 0]
    always = (scores[scores.column_order > 0].assign(perfect=lambda d: d.macro_f1 == 1)
              .groupby(["selector", "classifier"], sort=False).perfect.all())
    always = always[always].reset_index().groupby("selector", sort=False).size()
    n = random.perfect_combinations
    print(f"\nPerfect combinations (of 81): {summary.perfect_combinations.iloc[0]} in order 0; {n.min()} to {n.max()} "
          f"in the {len(random)} random orders (median {n.median():g})")
    print(f"  {always.sum()} in every random order: " + ", ".join(f"{s} {k}" for s, k in always.items()))
    values = scores.groupby(["selector", "classifier"], sort=False).macro_f1.nunique().groupby("selector", sort=False).max()
    print("  selectors with the same macro-F1 in every order: " + ", ".join(values.index[values == 1]))
    print("Share of their held-out fits that selected each feature, 20 random orders:")
    print(features.head(8).round(2).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4, help="parallel processes (default 4)")
    parser.add_argument("--orders", help="comma-separated column orders, 0-20 (spot check)")
    parser.add_argument("--selector", choices=cv.SELECTORS, help="run only this selector (spot check, scores only)")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT), help="folder for the jobs and result tables")
    args = parser.parse_args()
    orders = sorted({int(o) for o in args.orders.split(",")}) if args.orders else list(ORDERS)
    if not set(orders) <= set(ORDERS):
        parser.error("column orders are 0 to 20")
    selectors = [args.selector] if args.selector else cv.SELECTORS
    output_dir = Path(args.output_dir)
    jobs_dir = output_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(o, s, str(jobs_dir)) for o in orders for s in selectors]
    jobs.sort(key=lambda j: (j[1] not in rc.SLOW, j[0]))   
    print(f"{len(jobs)} jobs ({len(orders)} column orders x {len(selectors)} selectors), {args.workers} workers")
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for n, (job, status) in enumerate(pool.imap_unordered(compute, jobs), 1):
            print(f"  {n}/{len(jobs)} order {job[0]:2d} {job[1]:<13} {status}", flush=True)

    scores, features = tables(jobs_dir, orders, selectors)
    results = {"scores.csv": score_table(scores)}
    if not args.selector:
        results["summary.csv"] = summary_table(scores)
        results["feature_recurrence.csv"] = recurrence_table(scores, features)
    if not args.selector and not args.orders:
        results["feature_summary.csv"] = feature_summary_table(results["feature_recurrence.csv"])
        for name, table in results.items():
            table.to_csv(output_dir / name, index=False)
    print(f"\nComparison with {REFERENCE_DIR.relative_to(ROOT)}/:")
    for name, table in results.items():
        compare(table, name, orders, selectors)
    if "feature_summary.csv" in results:
        report(scores, results["summary.csv"], results["feature_summary.csv"])


if __name__ == "__main__":
    main()
