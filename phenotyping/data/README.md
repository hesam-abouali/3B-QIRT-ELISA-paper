# Phenotyping data

Nine rats in each experiment: Rat1–Rat3 LZ (`healthy`), Rat4–Rat6 OZ (`pre-diabetic`) and Rat7–Rat9 ZDF (`diabetic`). The profiles and features these files are computed from are in `../fed_state/data/` and `../gtt/data/`.

## feature_families_and_types.csv

341 rows, the 181 GTT and 160 fed-state candidate features (Fig. 4k).

| Column | Content |
|---|---|
| `state` | `GTT` or `Fed` |
| `feature` | feature name, as in `gtt_X.csv` or `fedstate_X.csv` |
| `source_category` | GTT feature category A–O of the GTT feature table, or the fed-state feature type of the fed feature table |
| `family` | hormone family: `Insulin`, `C-peptide`, `Glucagon`, `Glucose`, `Hormone + glucose` or `Cross-hormone` |
| `type` | feature type, with the same names in both experiments (for example `Peak kinetics`, `Oscillation patterns`, `AUC / exposure`) |

## sampling_density/ (`src/sampling_density.py`)

GTT designs (`design`), with the post-injection samples kept of 24 (0–61.3 min); every design also keeps the four pre-injection samples:

| `design` | Samples kept |
|---|---|
| `full` | every sample, 2.7 min apart (24) |
| `every2` | every second sample, about 5 min apart (13) |
| `every3` | every third sample, about 8 min apart (9) |
| `draws5` | the five blood-draw times, 0/15/30/45/60 min (5) |
| `draws4` | 0/15/30/60 min (4) |
| `draws3` | 0/30/60 min (3) |

Fed-state designs (`interval_min`): every 2.5 (the full record, 13 samples), 5, 7.5, 10 and 15 min, and 30 (0 and 30 min only).

A feature is `intact` at a design when Lin's concordance correlation coefficient (CCC) with its full-record values is at least 0.90 and the RMSE divided by the full-record range is at most 0.20, `degraded` otherwise, and `lost` when it is not defined for every rat or becomes constant across the rats (both over the rats with a full-record value).

| File | Rows | Columns |
|---|---|---|
| `gtt_peak_share.csv` | 54: 6 designs x 9 rats | `design`, `animal_id`, `group` (LZ, OZ or ZDF), highest C-peptide of the unsmoothed calibrated profile after the injection `c_peptide_peak_pM`, and its share of the full-record peak `c_peptide_peak_share` (SI Fig. S33) |
| `gtt_separation.csv` | 1086: 6 designs x 181 features | `design`, `feature`, Hedges' g of ZDF minus LZ `hedges_g_zdf_minus_lz` and the two-sided Student's t `p` (six LZ and ZDF rats, a missing value replaced by the median of the six; empty when the feature is constant) (Fig. 4j) |
| `gtt_recovery.csv` | 1086: 6 designs x 181 features | `design`, `feature`, `state` (`intact`, `degraded`, `lost`, or `constant on the full record`), `ccc` and normalized RMSE `nrmse` against the full record (nine rats) (SI Fig. S34a) |
| `gtt_disposition_index.csv` | 6: one per design | `design`; the C-peptide disposition index DI<sup>C,AUC</sup><sub>30</sub> of each rat, `Rat1`–`Rat9` (pM·min: area under the unsmoothed device C-peptide samples of the design from 0 to 30 min on the nominal clock, divided by HOMA-IR from the mean of the four pre-injection insulin samples and the glucose at t = 0; computed by `../gtt/figures/indices.py`, as Fig. 4f); Hedges' g of ZDF minus LZ `hedges_g_log_zdf_minus_lz` and the two-sided Student's t `p_log`, both on the log values (six LZ and ZDF rats). The `full` row uses the unsmoothed profile, so its values differ slightly from Fig. 4f, which uses the Hamming-smoothed one (p = 0.016 with either) |
| `fed_separation.csv` | 2880: 6 designs x 160 features x 3 pairs | `interval_min`, `feature`, `pair` (`OZ-LZ`, `ZDF-LZ` or `ZDF-OZ`), Hedges' g of the first minus the second phenotype `hedges_g` and the two-sided Student's t `p` (values after the missing-value rules below, the new-zero rule included; empty when a value is missing or the feature is constant) (Fig. 4j) |
| `fed_recovery.csv` | 960: 6 designs x 160 features | `interval_min`, `feature`, `state` and `state_without_new_zero_rule` (SI Fig. S34b) |

In the fed state, a value is set to missing at a design when the design has fewer samples than the feature needs (4 for oscillation features; 3 for kinetics, correlation, peak and rate features; 2 otherwise) or when the feature becomes constant across the nine rats. `state` also counts a feature as lost when it becomes 0 in a rat whose full-record value is not 0 (the new-zero rule: the feature code returns 0 for several undefined outputs); `state_without_new_zero_rule` does not.
