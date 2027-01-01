#!/usr/bin/env python3
"""Thin the device profiles to sparser sampling designs and recompute the features (SI Section S21, main-text
Fig. 4j, SI Figs. S33 and S34).

GTT  The unsmoothed calibrated profile of each rat (the calibration line of the paper applied to the signal without
     Hamming smoothing) is reduced to the post-injection samples of a design, and the features are recomputed by
     gtt/src/gtt_features.py. Every design keeps the four pre-injection samples (fasting baseline) and the glucose of
     the blood draws among its samples. Designs, post-injection samples kept (of 24, 0-61.3 min):
       full     every sample, 2.7 min apart (24)
       every2   every second sample, about 5 min apart (13)
       every3   every third sample, about 8 min apart (9)
       draws5   the five blood-draw times, 0/15/30/45/60 min (5)
       draws4   0/15/30/60 min (4)
       draws3   0/30/60 min (3)
     The C-peptide disposition index DI^C,AUC_30 of main-text Fig. 4f is recomputed at each design by the function of
     that panel (gtt/figures/indices.py) from the samples the design keeps: the area under the device C-peptide
     samples from 0 to 30 min (trapezoids on the nominal clock) divided by HOMA-IR (fasting insulin = mean of the four
     pre-injection samples, glucometer glucose at t = 0). Its LZ and ZDF values are compared by Student's t on the log
     scale, as in Fig. 4f.
Fed  The calibrated profile (13 samples, 0-30 min every 2.5 min) is reduced to the samples of a design, always with
     the samples at 0 and 30 min, and the features are recomputed by fed_state/src/fed_state_features.py and cleaned
     as for the classification matrix. Designs: every 2.5, 5, 7.5, 10 and 15 min, and 0/30 min. A value is set to
     missing at a design when
       - the design has fewer samples than the feature needs (4 for oscillation features; 3 for kinetics,
         correlation, peak and rate features; 2 otherwise);
       - the feature becomes constant across the nine rats although it varies on the full record;
       - (new-zero rule) the value becomes 0 in a rat whose full-record value is not 0, as the feature code returns 0
         for several undefined outputs. The recovery is given with and without this rule.

A feature is intact at a design when Lin's concordance correlation coefficient (CCC) with the full-record values is at
least 0.90 and the RMSE divided by the full-record range is at most 0.20, degraded otherwise, and lost when it is not
defined for every rat or becomes constant (over the rats with a full-record value).

Input   gtt/data/concentrations/concentration_timeseries.csv, gtt/data/raw/gtt_post_injection.csv,
        gtt/data/features/gtt_X.csv, gtt_meta.csv
        fed_state/data/concentrations/concentration_timeseries.csv, fed_state/data/raw/fed_state_raw_data.csv,
        fed_state/data/features/fedstate_X.csv, fedstate_meta.csv
Output  gtt_peak_share.csv   C-peptide peak of each rat at each GTT design and its share of the full-record peak
        gtt_separation.csv   Hedges' g (ZDF minus LZ) and Student's t p of the 181 classification features at each
                             GTT design (the six LZ and ZDF rats; a missing value is replaced by the median of the six)
        gtt_recovery.csv     state of the 181 features at each GTT design against the full record (nine rats)
        gtt_disposition_index.csv
                             DI^C,AUC_30 of each of the nine rats at each GTT design, with Hedges' g (ZDF minus LZ)
                             and Student's t p of the log values
        fed_separation.csv   Hedges' g (second minus first phenotype) and Student's t p of the 160 fed features, for
                             each phenotype pair and design
        fed_recovery.csv     state of the 160 fed features at each design, with and without the new-zero rule

Checks: the full GTT design with the Hamming-smoothed profile gives data/features/gtt_X.csv of the GTT folder and the
DI^C,AUC_30 values of main-text Fig. 4f, and the 2.5-min fed design gives data/features/fedstate_X.csv of the
fed-state folder. The outputs are compared with data/sampling_density/.

    python src/sampling_density.py [--output-dir DIR]          (seconds)
"""
import argparse
import contextlib
import filecmp
import importlib.util
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
GTT = ROOT.parent / "gtt"
FED = ROOT.parent / "fed_state"
DEFAULT_OUTPUT = ROOT / "outputs" / "sampling_density"
REFERENCE_DIR = ROOT / "data" / "sampling_density"
sys.path[:0] = [str(GTT / "src"), str(FED / "src"), str(GTT / "figures")]
from gtt_features import GTTFeatureExtractor  # noqa: E402
from fed_state_features import ComprehensiveFedStateAnalyzer  # noqa: E402
from indices import clinical_indices  # noqa: E402


def load(name, path):
    """Import a module of the GTT or fed-state folder under its own name (both folders have an extract_features.py)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gtt_extraction = load("gtt_extract_features", GTT / "src" / "extract_features.py")
fed_extraction = load("fed_extract_features", FED / "src" / "extract_features.py")

RATS = [f"Rat{i}" for i in range(1, 10)]
LZ, OZ, ZDF = RATS[:3], RATS[3:6], RATS[6:]
GROUP = {rat: "LZ" if rat in LZ else "OZ" if rat in OZ else "ZDF" for rat in RATS}

# GTT: post-injection samples 8/3 min apart; blood draws at samples 0, 6, 11, 17, 23 (0, 16, 29.3, 45.3, 61.3 min,
# plotted at 0, 15, 30, 45, 60 min)
GTT_DRAWS = [0, 6, 11, 17, 23]
GTT_DESIGNS = {"full": list(range(24)),
               "every2": [0, 2, 4, 6, 8, 10, 11, 13, 15, 17, 19, 21, 23],
               "every3": [0, 3, 6, 9, 11, 14, 17, 20, 23],
               "draws5": [0, 6, 11, 17, 23],
               "draws4": [0, 6, 11, 23],
               "draws3": [0, 11, 23]}
GTT_PROFILES = GTT / "data" / "concentrations" / "concentration_timeseries.csv"
GTT_GLUCOSE = GTT / "data" / "raw" / "gtt_post_injection.csv"

# fed state: sampling interval (min) of each design
FED_INTERVALS = [2.5, 5.0, 7.5, 10.0, 15.0, 30.0]
FED_PAIRS = [("LZ", "OZ"), ("LZ", "ZDF"), ("OZ", "ZDF")]
MINIMUM_SAMPLES = [("_osc_", 4), ("_kinetics_", 3), ("corr_", 3), ("correlation", 3), ("_peak_", 3), ("_rate_", 3),
                   ("_auc_", 2)]
CCC_MIN, NRMSE_MAX = 0.90, 0.20


# ---- statistics ----

def hedges_g(a, b):
    """Hedges' g of b minus a (pooled SD, small-sample correction); missing if the pooled SD is 0."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    df = len(a) + len(b) - 2
    pooled = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / df
    if not np.isfinite(pooled) or pooled <= 0:
        return np.nan
    return float((1 - 3 / (4 * df - 1)) * (b.mean() - a.mean()) / np.sqrt(pooled))


def student_p(a, b):
    """Two-sided Student's t-test; missing if a value is missing or all values are equal."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.var(np.r_[a, b]) == 0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return np.nan
    with np.errstate(all="ignore"):
        return float(stats.ttest_ind(b, a).pvalue)


def ccc(u, v):
    """Lin's concordance correlation coefficient (population moments)."""
    su, sv = u.var(), v.var()
    cov = ((u - u.mean()) * (v - v.mean())).mean()
    den = su + sv + (u.mean() - v.mean()) ** 2
    if den == 0:
        return 1.0 if np.allclose(u, v) else np.nan
    return float(2 * cov / den)


def nrmse(u, v):
    """RMSE of v against u, divided by the range of u."""
    span = u.max() - u.min()
    return float(np.sqrt(np.mean((v - u) ** 2)) / span) if span > 0 else (0.0 if np.allclose(u, v) else np.inf)


def recovery_state(full, thinned):
    """intact, degraded or lost, with the CCC and normalized RMSE, of the thinned values against the full record."""
    u, v = np.asarray(full, float), np.asarray(thinned, float)
    if not np.isfinite(v).all() or (np.ptp(v) == 0 and np.ptp(u) > 0):
        return "lost", np.nan, np.nan
    if np.allclose(u, v, rtol=0, atol=1e-12):
        return "intact", 1.0, 0.0
    c, e = ccc(u, v), nrmse(u, v)
    return ("intact" if c >= CCC_MIN and e <= NRMSE_MAX else "degraded"), c, e


# ---- GTT ----

class ThinnedGTT(GTTFeatureExtractor):
    """The GTT feature extractor; after the full file has been loaded and checked, only the pre-injection samples,
    the post-injection samples of the design and the blood draws among them are kept."""

    def __init__(self, keep, **options):
        self._keep = list(keep)
        super().__init__(**options)

    def _load_data(self, fmax_path, glucose_path):
        super()._load_data(fmax_path, glucose_path)
        wide = self._wide
        post_times = np.sort(wide.loc[wide.timepoint >= 0, "timepoint"].unique())
        if len(post_times) != 24:
            raise ValueError(f"expected 24 post-injection samples, found {len(post_times)}")
        kept = set(np.round(post_times[self._keep], 4))
        post = wide[wide.timepoint.round(4).isin(kept)]
        self._wide = (pd.concat([wide[wide.timepoint < 0], post]).sort_values(["animal_id", "timepoint"])
                      .reset_index(drop=True))
        draws = set(np.round(post_times[GTT_DRAWS], 4)) & kept
        self._elisa_src = self._elisa_src[self._elisa_src.timepoint.round(4).isin(draws)].reset_index(drop=True)


def gtt_features(design, signal="nonwindowed"):
    """The extractor and the 192 features of the nine rats at one design (signal: unsmoothed or windowed)."""
    with contextlib.redirect_stdout(io.StringIO()):
        extractor = ThinnedGTT(GTT_DESIGNS[design], fmax_csv=GTT_PROFILES, glucose_csv=GTT_GLUCOSE, signal_kind=signal,
                               animals=RATS)
        table = extractor.extract_all().set_index("animal_id").loc[RATS]
    table.loc[table["glucagon_nadir_pM"] <= gtt_extraction.NADIR_FLOOR_PM, "glucagon_rebound_ratio"] = np.nan
    return extractor, table


def c_peptide_peaks(extractor):
    """Highest post-injection C-peptide sample of each rat (pM)."""
    post = extractor._wide[extractor._wide.timepoint >= 0]
    return post.groupby("animal_id").c_peptide_pM.max().loc[RATS]


def disposition_index(extractor):
    """DI^C,AUC_30 of the nine rats from the samples the extractor kept, by the function of main-text Fig. 4f."""
    profiles = extractor._wide.rename(columns={f"{h}_pM": f"{h}_predicted_pM"
                                               for h in ("insulin", "c_peptide", "glucagon")})
    return clinical_indices(profiles, extractor._elisa_src).loc[RATS, "di_auc30_device"]


def separation_screen(X):
    """Hedges' g (ZDF minus LZ) and Student's t p of every column, the six LZ and ZDF rats, a missing value replaced
    by the median of the six."""
    X = X.loc[LZ + ZDF].astype(float)
    X = X.fillna(X.median())
    lz, zdf = X.loc[LZ].to_numpy(), X.loc[ZDF].to_numpy()
    with np.errstate(all="ignore"):
        p = stats.ttest_ind(zdf, lz, axis=0).pvalue
    g = [hedges_g(lz[:, j], zdf[:, j]) for j in range(X.shape[1])]
    return pd.DataFrame({"feature": X.columns, "hedges_g_zdf_minus_lz": g, "p": p})


def recovery(full, thinned):
    """State of every column of `thinned` against `full`, over the rats with a full-record value."""
    rows = []
    for feature in full.columns:
        u, v = full[feature].to_numpy(float), thinned[feature].to_numpy(float)
        have = np.isfinite(u)
        if not have.any():
            state, c, e = "undefined on the full record", np.nan, np.nan
        elif np.ptp(u[have]) == 0:
            state, c, e = "constant on the full record", np.nan, np.nan
        else:
            state, c, e = recovery_state(u[have], v[have])
        rows.append({"feature": feature, "state": state, "ccc": c, "nrmse": e})
    return pd.DataFrame(rows)


def same_values(a, b):
    """Same columns and the same values to a relative 1e-9 (missing in the same cells) after a CSV round trip of `a`;
    other NumPy, SciPy or pandas versions than those of requirements.txt change values at rounding level."""
    buffer = io.StringIO()
    a.reset_index(drop=True).to_csv(buffer, index=False)
    buffer.seek(0)
    a = pd.read_csv(buffer)
    return list(a.columns) == list(b.columns) and a.shape == b.shape and all(
        np.allclose(a[c].to_numpy(float), b[c].to_numpy(float), rtol=1e-9, atol=0, equal_nan=True)
        for c in a.columns)


def gtt():
    """The four GTT tables."""
    reference = pd.read_csv(GTT / "data" / "features" / "gtt_X.csv")
    columns = list(reference.columns)
    extractor, smoothed = gtt_features("full", signal="windowed")
    if not same_values(smoothed[columns], reference):
        raise ValueError("the full design with the smoothed profile does not give gtt_X.csv")
    paper = clinical_indices(pd.read_csv(GTT_PROFILES), pd.read_csv(GTT_GLUCOSE)).loc[RATS, "di_auc30_device"]
    if not np.allclose(disposition_index(extractor), paper, rtol=1e-6, atol=0):
        raise ValueError("the full design with the smoothed profile does not give the DI of Fig. 4f")
    print("  GTT: the full design with the Hamming-smoothed profile gives gtt_X.csv and the DI of Fig. 4f")

    peaks, screens, states, indices, full = [], [], [], [], None
    for design in GTT_DESIGNS:
        extractor, table = gtt_features(design)
        X = table.reindex(columns=columns).astype(float)       # features of a draw the design lacks: missing
        if full is None:
            full, full_peaks = X, c_peptide_peaks(extractor)
        peak = c_peptide_peaks(extractor)
        peaks.append(pd.DataFrame({"design": design, "animal_id": RATS, "group": [GROUP[r] for r in RATS],
                                   "c_peptide_peak_pM": peak.to_numpy(),
                                   "c_peptide_peak_share": (peak / full_peaks).to_numpy()}))
        screens.append(separation_screen(X).assign(design=design))
        states.append(recovery(full, X).assign(design=design))
        di = disposition_index(extractor)
        lz, zdf = np.log(di.loc[LZ]), np.log(di.loc[ZDF])
        indices.append({"design": design, **di.to_dict(), "hedges_g_log_zdf_minus_lz": hedges_g(lz, zdf),
                        "p_log": student_p(lz, zdf)})
        counts = states[-1].state.value_counts()
        print(f"  GTT {design:7s} {len(GTT_DESIGNS[design]):2d} samples: "
              + ", ".join(f"{counts.get(s, 0)} {s}" for s in ("intact", "degraded", "lost"))
              + f"; DI^C,AUC_30 ZDF vs LZ p = {indices[-1]['p_log']:.3f}")
    first = lambda frame: frame[["design"] + [c for c in frame.columns if c != "design"]]  # noqa: E731
    return {"gtt_peak_share.csv": pd.concat(peaks),
            "gtt_separation.csv": first(pd.concat(screens)),
            "gtt_recovery.csv": first(pd.concat(states)),
            "gtt_disposition_index.csv": pd.DataFrame(indices)}


# ---- fed state ----

def kept_times(concentrations, interval):
    """Sampling times of a design: every `interval` min from 0, as far as the record goes."""
    times = sorted(concentrations.timepoint.unique())
    kept = []
    for target in np.arange(0, max(times) + 0.01, interval):
        nearest = min(times, key=lambda t: abs(t - target))
        if abs(nearest - target) < 0.01:
            kept.append(float(nearest))
    return kept


def fed_features(concentrations, raw, times):
    """Feature matrix of the nine rats from the samples at `times`, cleaned as for the classification matrix
    (missing values left missing)."""
    with contextlib.redirect_stdout(io.StringIO()):
        wide = fed_extraction._merge_metadata(
            fed_extraction._pivot_calibrated(concentrations[concentrations.timepoint.isin(times)]), raw)
        with tempfile.TemporaryDirectory() as folder:
            source, metrics = os.path.join(folder, "input.csv"), os.path.join(folder, "metrics.csv")
            wide.to_csv(source, index=False)
            analyzer = ComprehensiveFedStateAnalyzer()
            analyzer.load_csv_data(source, format_type="long")
            analyzer.analyze_all_animals()
            analyzer.export_metrics_to_csv(metrics)
            table = pd.read_csv(metrics)
    table = table.rename(columns={c: c.replace("_raw_au", "_raw_pM") for c in table.columns if "_raw_au" in c})
    for column in table.select_dtypes(include="bool").columns:
        table[column] = table[column].astype(int)
    table = table.set_index(table.animal_id.astype(str)).loc[RATS]
    X = table.drop(columns=[c for c in fed_extraction.COMPROMISING_COLS if c in table.columns])
    X = X[[c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]].astype(float)
    for column in X.columns:
        infinite = np.isinf(X[column])
        if infinite.any():
            finite_max = X.loc[np.isfinite(X[column]), column].max()
            X.loc[infinite, column] = finite_max if pd.notna(finite_max) else 0.0
    return X


def minimum_samples(feature):
    for pattern, minimum in MINIMUM_SAMPLES:
        if pattern in feature.lower():
            return minimum
    return 2


def missingness(X, full, n_samples, new_zero_rule=True):
    """X with the values of the missing-value rules set to missing."""
    X = X.reindex(columns=full.columns)
    missing = X.isna()
    for c in X.columns:
        if n_samples < minimum_samples(c) or (full[c].nunique(dropna=True) > 1 and X[c].nunique(dropna=True) <= 1):
            missing[c] = True
    if new_zero_rule:
        missing |= pd.DataFrame(np.isclose(X.astype(float), 0.0, rtol=0, atol=1e-12)
                                & ~np.isclose(full.astype(float), 0.0, rtol=0, atol=1e-12),
                                index=X.index, columns=X.columns)
    return X.mask(missing)


def fed():
    """The two fed-state tables."""
    concentrations = pd.read_csv(FED / "data" / "concentrations" / "concentration_timeseries.csv")
    raw = pd.read_csv(FED / "data" / "raw" / "fed_state_raw_data.csv")
    full = pd.read_csv(FED / "data" / "features" / "fedstate_X.csv")
    full.index = pd.read_csv(FED / "data" / "features" / "fedstate_meta.csv").animal_id
    full = full.loc[RATS]
    varying = [c for c in full.columns if full[c].nunique() > 1]          # 160 candidate features
    group = pd.Series(GROUP)
    pairs, states = [], []
    for interval in FED_INTERVALS:
        times = kept_times(concentrations, interval)
        X = fed_features(concentrations, raw, times)
        if interval == FED_INTERVALS[0]:
            if not same_values(X.reindex(columns=full.columns), full.reset_index(drop=True)):
                raise ValueError("the 2.5-min design does not give fedstate_X.csv")
            print("  Fed: the 2.5-min design gives fedstate_X.csv")
            with_rule = without_rule = X.reindex(columns=full.columns)
        else:
            with_rule = missingness(X, full, len(times))
            without_rule = missingness(X, full, len(times), new_zero_rule=False)
        for feature in varying:
            states.append({"interval_min": interval, "feature": feature,
                           "state": recovery_state(full[feature], with_rule[feature])[0],
                           "state_without_new_zero_rule": recovery_state(full[feature], without_rule[feature])[0]})
            for a, b in FED_PAIRS:
                first, second = with_rule.loc[group == a, feature], with_rule.loc[group == b, feature]
                defined = bool(np.isfinite(first).all() and np.isfinite(second).all())
                pairs.append({"interval_min": interval, "feature": feature, "pair": f"{b}-{a}",
                              "hedges_g": hedges_g(first, second) if defined else np.nan,
                              "p": student_p(first, second) if defined else np.nan})
        counts = pd.DataFrame(states)
        counts = counts[counts.interval_min == interval].state.value_counts()
        print(f"  Fed every {interval:4g} min, {len(times):2d} samples: "
              + ", ".join(f"{counts.get(s, 0)} {s}" for s in ("intact", "degraded", "lost")) + " (new-zero rule)")
    return {"fed_separation.csv": pd.DataFrame(pairs), "fed_recovery.csv": pd.DataFrame(states)}


def compare_with_reference(output_dir, names):
    """Report whether each output file matches its copy in data/sampling_density/."""
    print(f"\nComparison with {REFERENCE_DIR.relative_to(ROOT)}/:")
    for name in names:
        new, ref = output_dir / name, REFERENCE_DIR / name
        if filecmp.cmp(new, ref, shallow=False):
            result = "identical"
        else:
            a, b = pd.read_csv(new), pd.read_csv(ref)
            numbers = a.select_dtypes("number").columns
            same = (a.shape == b.shape and a.columns.equals(b.columns)
                    and a.drop(columns=numbers).equals(b.drop(columns=numbers))
                    and np.allclose(a[numbers], b[numbers], rtol=1e-9, atol=0, equal_nan=True))
            result = "equal within rounding (relative 1e-9)" if same else "DIFFERENT"
        print(f"  {name}: {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT), help="folder for the six output CSVs")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = {**gtt(), **fed()}
    for name, table in tables.items():
        table.to_csv(output_dir / name, index=False)
    compare_with_reference(output_dir, tables)


if __name__ == "__main__":
    main()
