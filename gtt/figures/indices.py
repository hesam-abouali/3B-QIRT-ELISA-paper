"""Clinical indices of the GTT from the device profiles and from the ELISA blood samples.

Device  fasting = mean of the four pre-injection samples (-10 to -2.5 min) of the calibrated profile; during the test =
        the calibrated profile at the blood-sampling times (nearest sample), with the fasting mean at t = 0;
        correlations over the 24 samples from t = 0.
ELISA   the plate ELISA of the t = 0 blood sample (fasting) and of each blood sample (0, 15, 30, 45 and 60 min; Rat1 has
        no 45-min sample); correlations over those samples.
Glucose is the glucometer value at the blood samples in both.

Indices (insulin I in µU/mL = pM / 6, glucose G in mM; mg/dL = mM x 18 or x 18.0182)
  HOMA-IR = G0 I0 / 22.5;  HOMA-β = 20 I0 / (G0 - 3.5);  QUICKI = 1 / (log10 I0 + log10 G0[mg/dL])
  adapted Matsuda = 10000 / sqrt(G0 I0 Gmean Imean), means over the blood samples (mg/dL, µU/mL = pM x 0.167)
  insulin–glucagon r: Pearson r of the two profiles
C-peptide disposition index (trapezoids on the nominal clock; device: the whole post-injection profile, ELISA: the
blood samples)
  S_w = AUC C-peptide / AUC glucose over 0–w min;  DI^C_w = S_w / HOMA-IR (w = 30, 60);
  DI^C,AUC_30 = AUC C-peptide over 0–30 min / HOMA-IR
"""
import numpy as np
import pandas as pd

from figure_style import nominal_time

GROUPS = {"LZ": ["Rat1", "Rat2", "Rat3"], "OZ": ["Rat4", "Rat5", "Rat6"], "ZDF": ["Rat7", "Rat8", "Rat9"]}
SOURCES = ("device", "elisa")
HORMONES = ("insulin", "c_peptide", "glucagon")


def correlations(profiles, first, second, rats):
    """Pearson r between two calibrated profiles of each rat over the 24 samples from t = 0."""
    post = profiles[profiles.timepoint >= 0]
    return pd.Series({rat: np.corrcoef(post.loc[post.animal_id == rat, f"{first}_predicted_pM"],
                                       post.loc[post.animal_id == rat, f"{second}_predicted_pM"])[0, 1]
                      for rat in rats})


def clinical_indices(profiles, raw):
    """Every index of each of the nine rats, as <index>_device and <index>_elisa columns."""
    rows = []
    for group, rats in GROUPS.items():
        for rat in rats:
            prof = profiles[profiles.animal_id == rat].sort_values("timepoint")
            pre, post = prof[prof.timepoint < 0], prof[prof.timepoint >= 0]
            draws = raw[(raw.animal_id == rat) & raw.glucose_mM.notna()].sort_values("timepoint")
            g = draws.glucose_mM.to_numpy(float)
            tg, tc = nominal_time(draws.timepoint), nominal_time(post.timepoint)
            row = {"rat": rat, "group": group, "glucose_0_mM": g[0]}
            for source in SOURCES:
                if source == "device":
                    fasting = {h: pre[f"{h}_predicted_pM"].mean() for h in HORMONES}
                    insulin = np.array([prof.loc[(prof.timepoint - t).abs().idxmin(), "insulin_predicted_pM"]
                                        for t in draws.timepoint])
                    insulin[0] = fasting["insulin"]
                    r = np.corrcoef(post.insulin_predicted_pM, post.glucagon_predicted_pM)[0, 1]
                    t_c, c = tc, post.c_peptide_predicted_pM.to_numpy(float)
                else:
                    fasting = {h: float(draws[f"{h}_ELISA_pM"].iloc[0]) for h in HORMONES}
                    insulin = draws.insulin_ELISA_pM.to_numpy(float)
                    r = np.corrcoef(draws.insulin_ELISA_pM, draws.glucagon_ELISA_pM)[0, 1]
                    t_c, c = tg, draws.c_peptide_ELISA_pM.to_numpy(float)
                i0 = fasting["insulin"] / 6.0
                homa = g[0] * i0 / 22.5
                product = (g[0] * 18.0 * fasting["insulin"] * 0.167) * (g.mean() * 18.0 * insulin.mean() * 0.167)
                row.update({f"insulin_0_{source}": fasting["insulin"], f"c_peptide_0_{source}": fasting["c_peptide"],
                            f"glucagon_0_{source}": fasting["glucagon"], f"homa_ir_{source}": homa,
                            f"homa_beta_{source}": 20.0 * i0 / (g[0] - 3.5),
                            f"quicki_{source}": 1.0 / (np.log10(i0) + np.log10(g[0] * 18.0182)),
                            f"matsuda_{source}": 10000.0 / np.sqrt(product), f"insulin_glucagon_r_{source}": r})
                for w in (30, 60):
                    auc_c = np.trapezoid(c[t_c <= w + 1e-6], t_c[t_c <= w + 1e-6])
                    auc_g = np.trapezoid(g[tg <= w + 1e-6], tg[tg <= w + 1e-6])
                    row[f"s_{w}_{source}"] = auc_c / auc_g
                    row[f"di_{w}_{source}"] = auc_c / auc_g / homa
                    if w == 30:
                        row[f"di_auc30_{source}"] = auc_c / homa
            rows.append(row)
    return pd.DataFrame(rows).set_index("rat")
