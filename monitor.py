import pandas as pd
import numpy as np
from scipy import stats
import os
from utils import ensure_dir
import json

REPORT_DIR = "artifacts/monitor"

def ks_test_feature_distribution(ref: pd.DataFrame, current: pd.DataFrame, feature: str):
    # two-sample Kolmogorov-Smirnov test for continuous features
    try:
        stat, pvalue = stats.ks_2samp(ref[feature].values, current[feature].values)
    except Exception as e:
        stat, pvalue = np.nan, np.nan
    return float(stat), float(pvalue)

def compute_population_stability_index(expected, actual, buckets=10):
    def _get_bins(arr, nbins):
        return np.percentile(arr, np.linspace(0,100, nbins+1))
    try:
        bins = _get_bins(expected, buckets)
        expected_percents = np.histogram(expected, bins=bins)[0] / len(expected)
        actual_percents = np.histogram(actual, bins=bins)[0] / len(actual)
        # avoid division by zero
        expected_percents = np.where(expected_percents==0, 1e-6, expected_percents)
        actual_percents = np.where(actual_percents==0, 1e-6, actual_percents)
        psi_values = (expected_percents - actual_percents) * np.log(expected_percents / actual_percents)
        return float(np.sum(psi_values))
    except Exception:
        return float("nan")
    
    def monitor(ref_csv: str, current_csv: str, threshold_ks_p=0.01, psi_threshold=0.1):
        ensure_dir(REPORT_DIR)
        ref = pd.read_csv(ref_csv)
        current = pd.read_csv(current_csv)
        features = ref.columns.intersection(current.columns)

        results = {"feature_checks": {}, "alerts": []}

        for f in features:
        stat, pval = ks_test_feature_distribution(ref, current, f)
        psi = compute_population_stability_index(ref[f].values, current[f].values)
        res = {"ks_stat": stat, "ks_pvalue": pval, "psi": psi}
        results["feature_checks"][f] = res
        if pval < threshold_ks_p:
            results["alerts"].append({"feature": f, "type": "ks_drift", "pvalue": pval, "stat": stat})
        if psi > psi_threshold:
            results["alerts"].append({"feature": f, "type": "psi_shift", "psi": psi})

        with open(os.path.join(REPORT_DIR, "monitor_report.json"), "w") as f:
          json.dump(results, f, indent=2)
        return results

if __name__ == "__main__":
    # Example usage using test_sample.csv as both (no drift) - in CI you'd provide real current data
    r = monitor("data/test_sample.csv", "data/test_sample.csv")
    print("Monitor result keys:", r.keys())