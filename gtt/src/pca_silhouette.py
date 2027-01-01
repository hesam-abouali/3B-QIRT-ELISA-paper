#!/usr/bin/env python3
"""Grouping of the six LZ and ZDF rats in the unsupervised feature space (SI Section S17, SI Fig. S29 c).

The 181 features of gtt_X.csv are prepared as for the principal component analysis of SI Fig. S29 c, without
labels: the OZ rats are left out first, missing values are set to the feature median of the six rats, and every
feature is standardized (mean 0, SD 1 across the six rats). The silhouette score (Euclidean) is computed on these
standardized features for each of the ten ways of splitting the six rats into two groups of three; the LZ/ZDF
split has the highest score.

Input   data/features/gtt_X.csv, gtt_meta.csv
Output  silhouette.csv   one row per split: the group with Rat1, the other group, lz_zdf (the phenotype split),
                         silhouette, rank (1 = highest)

The output is compared with data/pca/.

    python src/pca_silhouette.py [--output-dir DIR]
"""
import argparse
import filecmp
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "features"
REFERENCE_DIR = ROOT / "data" / "pca"
DEFAULT_OUTPUT = ROOT / "outputs" / "pca"
LZ = ["Rat1", "Rat2", "Rat3"]
ZDF = ["Rat7", "Rat8", "Rat9"]


def standardized_features(rats=LZ + ZDF):
    """The 181 features of the given rats: missing values set to the rats' median, then standardized (ddof 0)."""
    X = pd.read_csv(FEATURES / "gtt_X.csv")
    X.index = pd.read_csv(FEATURES / "gtt_meta.csv").animal_id
    values = X.loc[rats].to_numpy(float)
    values = np.where(np.isnan(values), np.nanmedian(values, axis=0), values)
    return (values - values.mean(axis=0)) / values.std(axis=0, ddof=0)


def silhouettes():
    """Silhouette score of the ten 3-vs-3 splits of the six rats (each split once, named by the group with Rat1)."""
    rats = LZ + ZDF
    z = standardized_features(rats)
    rows = []
    for others in itertools.combinations(rats[1:], 2):
        group = [rats[0], *others]
        labels = [0 if rat in group else 1 for rat in rats]
        rows.append({"group_with_rat1": " ".join(group), "other_group": " ".join(r for r in rats if r not in group),
                     "lz_zdf": group == LZ, "silhouette": silhouette_score(z, labels)})
    table = pd.DataFrame(rows)
    table["rank"] = table.silhouette.rank(ascending=False, method="min").astype(int)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT), help="folder for silhouette.csv")
    out = Path(parser.parse_args().output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = silhouettes()
    table.to_csv(out / "silhouette.csv", index=False)
    with pd.option_context("display.width", 200):
        print(table.round(4).to_string(index=False))
    best = table.loc[table.silhouette.idxmax()]
    print(f"\nHighest silhouette: {best.group_with_rat1} vs {best.other_group} ({best.silhouette:.3f}); "
          f"the LZ/ZDF split ranks {int(table.loc[table.lz_zdf, 'rank'].iloc[0])} of {len(table)}")

    print(f"\nComparison with {REFERENCE_DIR.relative_to(ROOT)}/:")
    new, ref = out / "silhouette.csv", REFERENCE_DIR / "silhouette.csv"
    if filecmp.cmp(new, ref, shallow=False):
        result = "identical"
    else:
        a, b = pd.read_csv(new), pd.read_csv(ref)
        same = (a.drop(columns="silhouette").equals(b.drop(columns="silhouette"))
                and np.allclose(a.silhouette, b.silhouette, rtol=1e-9, atol=0))
        result = "equal within rounding (relative 1e-9)" if same else "DIFFERENT"
    print(f"  silhouette.csv: {result}")


if __name__ == "__main__":
    main()
