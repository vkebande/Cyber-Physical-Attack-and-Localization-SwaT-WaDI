from pathlib import Path
from zipfile import ZipFile
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


ROOT = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT / "packages"
OUTPUT_DIR = ROOT / "validation_curve_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

SWAT_ZIP = PACKAGE_DIR / "SWaT_Official_Final_Experimental_Package.zip"
WADI_ZIP = PACKAGE_DIR / "WADI_Official_Final_Experimental_Package.zip"

METHODS = [
    "Autoencoder",
    "Isolation Forest",
    "Temporal XGBoost",
    "Late-Fusion Ensemble",
]

COLORS = {
    "Autoencoder": "#1f77b4",
    "Isolation Forest": "#ff7f0e",
    "Temporal XGBoost": "#2ca02c",
    "Late-Fusion Ensemble": "#d62728",
}


def extract_member(archive_path, suffix, destination):
    with ZipFile(archive_path) as archive:
        matches = [name for name in archive.namelist() if name.endswith(suffix)]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {suffix} in {archive_path.name}; found {matches}")
        with archive.open(matches[0]) as source, open(destination, "wb") as target:
            target.write(source.read())


def load_npz_member(archive_path, suffix):
    with tempfile.NamedTemporaryFile(suffix=".npz") as temporary:
        extract_member(archive_path, suffix, temporary.name)
        with np.load(temporary.name) as data:
            return {key: data[key].copy() for key in data.files}


def load_validation_labels(archive_path, suffix):
    with tempfile.NamedTemporaryFile(suffix=".parquet") as temporary:
        extract_member(archive_path, suffix, temporary.name)
        frame = pd.read_parquet(temporary.name, columns=["attack"])
    return frame["attack"].astype(np.int8).to_numpy()


def load_swat():
    labels = load_validation_labels(SWAT_ZIP, "swat_validation.parquet")
    anomaly = load_npz_member(SWAT_ZIP, "swat_anomaly_scores.npz")
    detection = load_npz_member(SWAT_ZIP, "swat_detection_scores.npz")
    scores = {
        "Autoencoder": anomaly["ae_validation"],
        "Isolation Forest": anomaly["isolation_validation"],
        "Temporal XGBoost": detection["xgb_validation"],
        "Late-Fusion Ensemble": detection["ensemble_validation"],
    }
    return labels, scores


def load_wadi():
    labels = load_validation_labels(WADI_ZIP, "wadi_validation.parquet")
    anomaly = load_npz_member(WADI_ZIP, "wadi_anomaly_scores.npz")
    detection = load_npz_member(WADI_ZIP, "wadi_detection_probabilities.npz")
    late_fusion = load_npz_member(WADI_ZIP, "wadi_late_fusion_scores.npz")
    scores = {
        "Autoencoder": anomaly["ae_validation"],
        "Isolation Forest": anomaly["if_validation"],
        "Temporal XGBoost": detection["xgboost_validation"],
        "Late-Fusion Ensemble": late_fusion["validation"],
    }
    return labels, scores


def validate_lengths(labels, scores, dataset):
    for method, values in scores.items():
        if len(values) != len(labels):
            raise ValueError(
                f"{dataset} {method}: {len(values)} scores for {len(labels)} labels"
            )


def plot_roc(axis, labels, scores, dataset, panel):
    for method in METHODS:
        fpr, tpr, _ = roc_curve(labels, scores[method])
        auc = roc_auc_score(labels, scores[method])
        axis.plot(
            fpr,
            tpr,
            color=COLORS[method],
            linewidth=1.9,
            label=f"{method} (AUC={auc:.3f})",
        )
    axis.plot([0, 1], [0, 1], "--", color="0.45", linewidth=1.0,
              label="Random classifier")
    axis.set_title(f"({panel}) {dataset} Validation ROC", fontweight="bold")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.legend(loc="lower right", fontsize=7.2, frameon=True)


def plot_pr(axis, labels, scores, dataset, panel):
    for method in METHODS:
        precision, recall, _ = precision_recall_curve(labels, scores[method])
        ap = average_precision_score(labels, scores[method])
        axis.plot(
            recall,
            precision,
            color=COLORS[method],
            linewidth=1.9,
            label=f"{method} (AP={ap:.3f})",
        )
    prevalence = labels.mean()
    axis.axhline(
        prevalence,
        linestyle="--",
        color="0.45",
        linewidth=1.0,
        label=f"Attack prevalence ({prevalence:.3f})",
    )
    axis.set_title(f"({panel}) {dataset} Validation Precision–Recall", fontweight="bold")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.legend(loc="lower left", fontsize=7.2, frameon=True)


def metrics_frame(dataset, labels, scores):
    return pd.DataFrame(
        [
            {
                "dataset": dataset,
                "method": method,
                "roc_auc": roc_auc_score(labels, scores[method]),
                "pr_auc": average_precision_score(labels, scores[method]),
                "attack_prevalence": labels.mean(),
            }
            for method in METHODS
        ]
    )


def main():
    swat_labels, swat_scores = load_swat()
    wadi_labels, wadi_scores = load_wadi()
    validate_lengths(swat_labels, swat_scores, "SWaT")
    validate_lengths(wadi_labels, wadi_scores, "WADI")

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    figure, axes = plt.subplots(2, 2, figsize=(11.2, 8.1))
    plot_roc(axes[0, 0], swat_labels, swat_scores, "SWaT", "a")
    plot_pr(axes[0, 1], swat_labels, swat_scores, "SWaT", "b")
    plot_roc(axes[1, 0], wadi_labels, wadi_scores, "WADI", "c")
    plot_pr(axes[1, 1], wadi_labels, wadi_scores, "WADI", "d")
    figure.tight_layout(pad=2.0, w_pad=1.4, h_pad=2.0)

    png_path = OUTPUT_DIR / "swat_wadi_validation_curves.png"
    pdf_path = OUTPUT_DIR / "swat_wadi_validation_curves.pdf"
    figure.savefig(png_path, dpi=600, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)

    metrics = pd.concat(
        [
            metrics_frame("SWaT", swat_labels, swat_scores),
            metrics_frame("WADI", wadi_labels, wadi_scores),
        ],
        ignore_index=True,
    )
    metrics.to_csv(OUTPUT_DIR / "validation_curve_metrics.csv", index=False)
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nSaved: {pdf_path}")
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
