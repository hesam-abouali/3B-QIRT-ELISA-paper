# QIRT-ELISA glucose tolerance test analysis

Code and data of the glucose tolerance test (GTT) analysis of the paper: 9 rats (LZ, OZ and ZDF, 3 each), from the normalized QIRT-ELISA profiles of insulin, C-peptide and glucagon to the classification results and figures.

**[walkthrough.ipynb](walkthrough.ipynb)** goes through every step with its results. The files in `data/` and their columns are described in [data/README.md](data/README.md).

| Step | Script | Data used in the paper |
|---|---|---|
| Raw data | — | `data/raw/` |
| Calibration to concentration | `src/calibrate.py` | `data/concentrations/` |
| Held-out ELISA check (SI Fig. S22) | `src/held_out_elisa.py` | `data/concentrations/held_out_elisa*.csv` |
| Feature extraction | `src/extract_features.py` (features defined in `gtt_features.py`) | `data/features/` |
| Nested cross-validation of 81 selector–classifier combinations, for all 20 label assignments | `src/run_classification.py` (engine: `nested_cv.py`) | `data/classification/` |
| Perfect combinations, exact label test, feature recurrence | `src/summarize.py` | — |
| Silhouette scores of the ten 3-vs-3 splits of the six rats, without labels (SI Section S17, SI Fig. S29 c) | `src/pca_silhouette.py` | `data/pca/` |
| Dependence on the column order, true labels (SI Section S17) | `src/column_order.py` | `data/column_order/` |
| Figures (Fig. 3 b–c, SI Figs. S22–S29, S31 and S32) | `figures/fig3.py`, `figures/si_profiles.py`, `figures/si_physiology.py`, `figures/si_classification.py` (clinical indices: `figures/indices.py`) | — |

Main-text Fig. 4 c–h and k (clinical indices, insulin–glucagon correlation, the top GTT features and the hormone families and feature types) is drawn in [`../phenotyping/`](../phenotyping/) from the files in `data/`.

Labels in the files: `healthy` = LZ, `pre-diabetic` = OZ, `diabetic` = ZDF. The classification scores the three LZ and three ZDF rats. The OZ rats are in every training set with the diabetic label.

## How to run

With Python 3.13, from this folder:

```bash
pip install -r ../requirements.txt
python src/calibrate.py
python src/held_out_elisa.py
python src/extract_features.py
python src/summarize.py
python src/pca_silhouette.py
```

## Reproducibility

The calibration and the features were computed with Python 3.13.5, NumPy 2.1.3, pandas 2.2.3 and SciPy 1.15.3 on macOS arm64; with these versions both reproduce their files byte for byte, and the figures are pixel-identical to the paper's with matplotlib 3.10.0. The classification results in `data/classification/` were computed on Linux x86-64 with Python 3.10, NumPy 2.0.2, SciPy 1.13.1, pandas 2.3.3, and scikit-learn 1.6.1; in other environments, a few combinations can select slightly different features. The column-order runs in `data/column_order/` were computed on macOS arm64 with Python 3.13.5, NumPy 2.1.3, pandas 2.2.3, SciPy 1.15.3 and scikit-learn 1.6.1; there, the column order of the paper gives 29 perfect combinations.

The selected features of the mutual-information, mRMR, random-forest, Kruskal–Wallis and lasso selectors depend on the order of the columns in `gtt_X.csv`. In 20 random column orders, 23 to 36 of the 81 combinations classify all six rats correctly, 23 of them in every order (SI Section S17).
