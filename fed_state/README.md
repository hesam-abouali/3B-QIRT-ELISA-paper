# QIRT-ELISA fed-state analysis

Code and data for the fed-state analysis in the paper: 9 rats (LZ, OZ, and ZDF; n=3 per phenotype)<br>

From the normalized QIRT-ELISA profiles of insulin, C-peptide, and glucagon to the classification results and figures.

**[walkthrough.ipynb](walkthrough.ipynb)** goes through every step with its results. The files in `data/` and their columns are described in [data/README.md](data/README.md).

| Step | Script | Data used in the paper |
|---|---|---|
| Raw data | — | `data/raw/fed_state_raw_data.csv` |
| Calibration to concentration | `src/calibrate.py` | `data/concentrations/` |
| Feature extraction | `src/extract_features.py` (features defined in `fed_state_features.py`) | `data/features/` |
| Nested cross-validation of 81 selector–classifier combinations | `src/run_classification.py` (engine: `nested_cv.py`) | `data/classification/` |
| Permutation test | `src/run_permutation_test.py` | `data/permutation/` |
| Dependence on the column order (SI Section S10.7, Table S11) | `src/column_order.py` | `data/column_order/` |
| Class probabilities | `src/predictive_confidence.py` | `data/classification/confidence_by_rat.csv` |
| SHAP values | `src/shap_values.py` | `data/shap/` |
| SHAP shares of the three recipes tied at the best macro-F1 (SI Table S10) | `src/shap_tied_recipes.py` | `data/shap/` |
| Figures (Fig. 2 b–d, SI Figs. S13–S15, S17, S19 and S20) | `figures/fig2.py`, `figures/si_overview.py` (SI Fig. S15 d–i), `figures/si.py` | — |

Main-text Fig. 4 a–b (the six fed-state features and the SHAP shares) is drawn in [`../phenotyping/`](../phenotyping/) from the files in `data/`.

Labels in the files: `healthy` = LZ, `pre-diabetic` = OZ, `diabetic` = ZDF.

## How to run

With Python 3.13, from this folder:

```bash
pip install -r ../requirements.txt
python src/calibrate.py
python src/extract_features.py
python src/run_classification.py
```

## Reproducibility

The results in `data/` were computed with Python 3.13.5, NumPy 2.1.3, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, and shap 0.50.0 on macOS arm64. With these versions:

- The calibration and the feature extraction reproduce their files byte for byte.
- The nested cross-validation reproduces all 72 deterministic combinations exactly; the nine `LogReg_L1` combinations (saga solver without a fixed random state) can change between runs and are not among the reported recipes.
- The class probabilities, the SHAP values, the checked permutation draws, and the column-order runs are identical.

The macro-F1 of the mRMR recipes depends on the order of the columns in `fedstate_X.csv`, because the mutual-information estimates of scikit-learn add a small noise column by column. In 20 random column orders, the median macro-F1 was 0.656 (LogReg_L2), 0.567 (SVM_linear) and 0.679 (KNN), against 0.886 in the order of the file (SI Section S10.7, Table S11).
