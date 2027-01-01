# QIRT-ELISA phenotyping: fed state and GTT together

Code and data for the parts of the paper that use both experiments: the features and clinical indices that separate the LZ, OZ and ZDF rats (main-text Fig. 4), and how these features change when the device profiles are sampled less often (SI Section S21, SI Figs. S33 and S34).

The fed-state and GTT results come from the files in [`../fed_state/data/`](../fed_state/data/) and [`../gtt/data/`](../gtt/data/). **[walkthrough.ipynb](walkthrough.ipynb)** goes through every step with its results. The files in `data/` and their columns are described in [data/README.md](data/README.md).

| Step | Script | Data used in the paper |
|---|---|---|
| Feature map: hormone family and feature type of every candidate feature | — | `data/feature_families_and_types.csv` |
| Sampling density: the profiles downsampled to sparser sampling designs, and features recomputed | `src/sampling_density.py` | `data/sampling_density/` |
| Fig. 4 a–k | `figures/fig4.py` | — |
| SI Figs. S33 and S34 | `figures/si.py` | — |

Fig. 4 panels:

| Panel | Content | Input |
|---|---|---|
| a | six top-ranked fed-state features: z-scores and Hedges' g of the three phenotype pairs | fed-state features |
| b | share of each held-out rat's fold-specific SHAP attributions in three measurement groups | fed-state SHAP values |
| c–g | HOMA-IR, QUICKI, adapted Matsuda index, C-peptide disposition index and insulin–glucagon correlation of the LZ and ZDF rats in the GTT | GTT profiles (clinical indices: `../gtt/figures/indices.py`) |
| h | the six GTT features selected most often in the held-out fits of the 28 perfect combinations | GTT features and selections |
| i | every candidate feature compared between the phenotypes, with Benjamini–Hochberg counts | fed-state and GTT features |
| j | sampling designs at which the group differences of the features of a and h are kept | `data/sampling_density/` |
| k | hormone family and feature type of the features selected in the GTT and in the fed state | selections of both experiments, `data/feature_families_and_types.csv` |

## How to run

With Python 3.13, from this folder:

```bash
pip install -r ../requirements.txt
python src/sampling_density.py
python figures/fig4.py
python figures/si.py
```

## Reproducibility

With Python 3.13.5, NumPy 2.1.3, pandas 2.2.3, SciPy 1.15.3 and matplotlib 3.10.0 on macOS arm64, `sampling_density.py` reproduces the files in `data/sampling_density/`.
