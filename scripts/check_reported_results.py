"""Validate headline manuscript values against committed result tables."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SWAT = ROOT / "results" / "swat"
WADI = ROOT / "results" / "wadi"


def close(actual, expected, tolerance=5e-4):
    if abs(float(actual) - expected) > tolerance:
        raise AssertionError(f"Expected {expected}, found {actual}")


def select_method(frame, pattern):
    rows = frame[frame["method"].str.contains(pattern, case=False, regex=True)]
    if len(rows) != 1:
        raise AssertionError(f"Expected one method matching {pattern!r}; found {len(rows)}")
    return rows.iloc[0]


def main():
    swat = pd.read_csv(SWAT / "swat_final_test_results.csv")
    wadi = pd.read_csv(WADI / "wadi_final_test_results.csv")

    swat_ae = select_method(swat, r"Autoencoder")
    swat_if = select_method(swat, r"Isolation Forest")
    swat_fusion = select_method(swat, r"Fusion Ensemble")
    wadi_fusion = select_method(wadi, r"Fusion Ensemble")

    close(swat_ae["roc_auc"], 0.9121)
    close(swat_ae["pr_auc"], 0.5940)
    close(swat_if["f1"], 0.2925)
    close(swat_fusion["f1"], 0.0593)
    close(wadi_fusion["f1"], 0.3184)
    close(wadi_fusion["roc_auc"], 0.8390)
    close(wadi_fusion["pr_auc"], 0.2735)
    close(wadi_fusion["balanced_accuracy"], 0.6040)

    swat_events = pd.read_csv(SWAT / "swat_test_event_summary.csv")
    wadi_events = pd.read_csv(WADI / "wadi_test_event_summary.csv")
    swat_if_event = select_method(swat_events, r"Isolation Forest")
    swat_fusion_event = select_method(swat_events, r"Fusion Ensemble")
    wadi_fusion_event = select_method(wadi_events, r"Fusion Ensemble")

    assert int(swat_if_event["detected_events"]) == 5
    assert int(swat_fusion_event["detected_events"]) == 3
    assert int(wadi_fusion_event["detected_events"]) == 3
    close(wadi_fusion_event["median_delay_seconds"], 25.0)

    swat_loc = pd.read_csv(SWAT / "swat_localization_summary.csv").iloc[0]
    wadi_loc = pd.read_csv(WADI / "wadi_test_localization_summary.csv").iloc[0]
    close(swat_loc["top_5_component_hit_rate"], 0.6667)
    close(swat_loc["zone_accuracy_detected_events"], 0.6667)
    close(wadi_loc["top_5_component_hit_rate"], 0.6667)
    close(wadi_loc["zone_accuracy_detected_events"], 0.6667)

    print("All committed headline results match the manuscript values.")


if __name__ == "__main__":
    main()

