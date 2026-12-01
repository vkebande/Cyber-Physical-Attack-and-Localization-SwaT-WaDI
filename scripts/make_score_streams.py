from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SWAT = ROOT / "work_scores/swat/SWaT_Official_Final_Experimental_Package"
WADI = ROOT / "work_scores/wadi"
OUT = ROOT / "score_stream_figure"
OUT.mkdir(exist_ok=True)


def empirical_percentile(reference, values):
    reference = np.sort(np.asarray(reference, dtype=np.float64))
    values = np.asarray(values, dtype=np.float64)
    return np.searchsorted(reference, values, side="right") / len(reference)


def threshold_lookup(path):
    frame = pd.read_csv(path)
    return dict(zip(frame["method"], frame["threshold"]))


def contiguous_intervals(labels):
    labels = np.asarray(labels, dtype=np.int8)
    padded = np.r_[0, labels, 0]
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return list(zip(starts, ends))


def load_swat():
    test = pd.read_parquet(SWAT / "event_safe_splits/swat_test.parquet")
    train = pd.read_parquet(SWAT / "event_safe_splits/swat_train.parquet")
    anomaly = np.load(SWAT / "results/swat_anomaly_scores.npz")
    detection = np.load(SWAT / "results/swat_detection_scores.npz")
    raw_thresholds = threshold_lookup(
        SWAT / "results/swat_validation_selected_thresholds.csv"
    )

    xgb_normal = detection["xgb_train"][train["attack"].to_numpy() == 0]
    references = {
        "Autoencoder": anomaly["ae_normal"],
        "Isolation Forest": anomaly["isolation_normal"],
        "Temporal XGBoost": xgb_normal,
    }
    raw_test = {
        "Autoencoder": anomaly["ae_test"],
        "Isolation Forest": anomaly["isolation_test"],
        "Temporal XGBoost": detection["xgb_test"],
    }
    scores = {
        name: empirical_percentile(references[name], values)
        for name, values in raw_test.items()
    }
    scores["Late-fusion score"] = detection["ensemble_test"].astype(float)

    thresholds = {
        name: float(empirical_percentile(references[name], [raw_thresholds[name]])[0])
        for name in references
    }
    thresholds["Late-fusion score"] = raw_thresholds[
        "Proposed Late-Fusion Ensemble"
    ]
    return test, scores, thresholds


def load_wadi():
    test = pd.read_parquet(WADI / "splits/wadi_test.parquet")
    calibrated = np.load(WADI / "models/wadi_late_fusion_scores.npz")
    anomaly = np.load(WADI / "models/wadi_anomaly_scores.npz")
    detection = np.load(WADI / "models/wadi_detection_probabilities.npz")
    raw_thresholds = threshold_lookup(WADI / "results/wadi_selected_thresholds.csv")

    xgb_normal = detection["xgboost_train"][
        pd.read_parquet(WADI / "splits/wadi_train.parquet")["attack"].to_numpy() == 0
    ]
    references = {
        "Autoencoder": anomaly["ae_normal"],
        "Isolation Forest": anomaly["if_normal"],
        "Temporal XGBoost": xgb_normal,
    }
    scores = {
        "Autoencoder": calibrated["autoencoder_test_calibrated"].astype(float),
        "Isolation Forest": calibrated["isolation_test_calibrated"].astype(float),
        "Temporal XGBoost": calibrated["xgboost_test_calibrated"].astype(float),
        "Late-fusion score": calibrated["test"].astype(float),
    }
    thresholds = {
        name: float(empirical_percentile(references[name], [raw_thresholds[name]])[0])
        for name in references
    }
    thresholds["Late-fusion score"] = raw_thresholds[
        "Proposed Late-Fusion Ensemble"
    ]
    return test, scores, thresholds


def draw():
    swat = load_swat()
    wadi = load_wadi()
    datasets = [("SWaT", *swat), ("WADI", *wadi)]
    rows = ["Autoencoder", "Isolation Forest", "Temporal XGBoost", "Late-fusion score"]
    colors = {
        "Autoencoder": "#1f77b4",
        "Isolation Forest": "#2ca02c",
        "Temporal XGBoost": "#d98c00",
        "Late-fusion score": "#6f42c1",
    }

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(4, 2, figsize=(11.8, 7.6), sharex="col", sharey=False)

    for col, (dataset_name, test, scores, thresholds) in enumerate(datasets):
        x = np.arange(len(test))
        intervals = contiguous_intervals(test["attack"].to_numpy())
        for row, name in enumerate(rows):
            ax = axes[row, col]
            for start, end in intervals:
                ax.axvspan(start, end, color="#d62728", alpha=0.13, linewidth=0)
            ax.plot(x, scores[name], color=colors[name], linewidth=0.55, rasterized=True)
            if name == "Late-fusion score":
                ax.axhline(
                    thresholds[name], color="black", linestyle="--", linewidth=0.8,
                    label=r"Frozen fusion threshold $\tau^*$"
                )
            visible_min = float(np.min(scores[name]))
            visible_max = float(np.max(scores[name]))
            if name == "Late-fusion score":
                visible_min = min(visible_min, float(thresholds[name]))
                visible_max = max(visible_max, float(thresholds[name]))
            span = max(visible_max - visible_min, 0.02)
            margin = 0.07 * span
            ax.set_ylim(
                max(0.0, visible_min - margin),
                min(1.005, visible_max + margin),
            )
            ax.set_xlim(0, len(test) - 1)
            ax.grid(True, alpha=0.20, linewidth=0.5)
            if col == 0:
                ax.set_ylabel(f"{name}\n(percentile)")
            if row == 0:
                ax.set_title(dataset_name, fontweight="bold")
            if row == 3:
                ax.set_xlabel("Chronological test-observation index")

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [
        Patch(facecolor="#d62728", alpha=0.13, label="Official attack interval"),
        Line2D([0], [0], color="black", linestyle="--", linewidth=0.8,
               label=r"Frozen fusion threshold $\tau^*$"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.998))
    fig.subplots_adjust(top=0.94, bottom=0.08, left=0.10, right=0.985,
                        hspace=0.20, wspace=0.12)

    png = OUT / "swat_wadi_calibrated_score_streams.png"
    pdf = OUT / "swat_wadi_calibrated_score_streams.pdf"
    fig.savefig(png, dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    summary = []
    for dataset_name, test, scores, thresholds in datasets:
        summary.append({
            "dataset": dataset_name,
            "test_observations": len(test),
            "attack_observations": int(test["attack"].sum()),
            "attack_intervals": len(contiguous_intervals(test["attack"])),
            **{f"{k}_calibrated_threshold": v for k, v in thresholds.items()},
        })
    pd.DataFrame(summary).to_csv(OUT / "score_stream_figure_audit.csv", index=False)

    (OUT / "overleaf_insertion.tex").write_text(
        "Figure~\\ref{fig:calibrated-score-streams} shows how the calibrated detector scores evolved across the untouched chronological test partitions. The shaded intervals denote official attacks, while the dashed lines in the fused-score panels represent the validation-selected fusion thresholds frozen before test evaluation. The score trajectories illustrate the dataset-dependent behavior of the individual detectors and help explain why late fusion improved event coverage on WADI but did not outperform the strongest individual detector on SWaT.\n\n"
        "\\begin{figure*}[!t]\n"
        "    \\centering\n"
        "    \\includegraphics[width=\\textwidth]{figures/swat_wadi_calibrated_score_streams.pdf}\n"
        "    \\caption{Calibrated detector and late-fusion scores across the untouched SWaT (left) and WADI (right) test partitions. Shaded regions denote official attack intervals; dashed horizontal lines in the fused-score panels denote the validation-selected fusion thresholds $\\tau^{*}$ frozen before test evaluation.}\n"
        "    \\label{fig:calibrated-score-streams}\n"
        "\\end{figure*}\n"
    )

    print(png)
    print(pdf)


if __name__ == "__main__":
    draw()
