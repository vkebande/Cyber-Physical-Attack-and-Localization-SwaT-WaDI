from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap


ROOT = Path(__file__).resolve().parent
PACKAGE_DIR = ROOT / "packages"
OUTPUT_DIR = ROOT / "combined_event_matrix_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

SWAT_PACKAGE = PACKAGE_DIR / "SWaT_Official_Final_Experimental_Package.zip"
WADI_PACKAGE = PACKAGE_DIR / "WADI_Official_Final_Experimental_Package.zip"

METHOD_ORDER = [
    "Autoencoder",
    "Isolation Forest",
    "Temporal XGBoost",
    "Late-Fusion Ensemble",
]

METHOD_RENAME = {
    "Proposed Late-Fusion Ensemble": "Late-Fusion Ensemble",
    "Proposed Ensemble": "Late-Fusion Ensemble",
}


def read_csv_from_zip(package, suffix):
    with ZipFile(package) as archive:
        matches = [name for name in archive.namelist() if name.endswith(suffix)]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {suffix}; found {matches}")
        return pd.read_csv(archive.open(matches[0]))


def event_matrix(frame):
    frame = frame.copy()
    frame["method"] = frame["method"].replace(METHOD_RENAME)
    events = sorted(frame["event_id"].unique())
    matrix = (
        frame.pivot(index="method", columns="event_id", values="detected")
        .reindex(index=METHOD_ORDER, columns=events)
        .astype(int)
        .to_numpy()
    )
    return events, matrix


def draw_matrix(axis, matrix, events, title, show_ylabels):
    cmap = ListedColormap(["#b9002f", "#08783f"])
    axis.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(np.arange(len(events)), [f"Event {event}" for event in events])
    axis.tick_params(axis="x", labelrotation=35)
    axis.set_title(title, fontweight="bold")

    axis.set_yticks(np.arange(len(METHOD_ORDER)))
    if show_ylabels:
        axis.set_yticklabels(METHOD_ORDER)
    else:
        axis.set_yticklabels([])
        axis.tick_params(axis="y", length=0)

    axis.set_xticks(np.arange(-0.5, len(events), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(METHOD_ORDER), 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.8, alpha=0.2)
    axis.tick_params(which="minor", bottom=False, left=False)

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                "Detected" if matrix[row, column] else "Missed",
                ha="center",
                va="center",
                fontsize=7.5,
                color="black",
            )


def main():
    swat_frame = read_csv_from_zip(
        SWAT_PACKAGE,
        "swat_test_event_results.csv",
    )
    wadi_frame = read_csv_from_zip(
        WADI_PACKAGE,
        "wadi_test_event_level_results.csv",
    )

    swat_events, swat_matrix = event_matrix(swat_frame)
    wadi_events, wadi_matrix = event_matrix(wadi_frame)

    expected_totals = {
        "SWaT": [2, 5, 2, 3],
        "WADI": [2, 0, 1, 3],
    }
    if swat_matrix.sum(axis=1).tolist() != expected_totals["SWaT"]:
        raise ValueError("SWaT event totals do not match the reported results")
    if wadi_matrix.sum(axis=1).tolist() != expected_totals["WADI"]:
        raise ValueError("WADI event totals do not match the reported results")

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8.5,
    })

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(13.2, 4.2),
        gridspec_kw={"width_ratios": [7, 4]},
    )
    draw_matrix(axes[0], swat_matrix, swat_events, "(a) SWaT", True)
    draw_matrix(axes[1], wadi_matrix, wadi_events, "(b) WADI", False)
    figure.suptitle(
        "Detection of Temporally Unseen Test Events",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    figure.supxlabel("Official attack scenario", fontsize=9.5, y=0.01)
    figure.tight_layout(w_pad=1.0, rect=(0, 0.04, 1, 1))

    pdf_path = OUTPUT_DIR / "swat_wadi_event_detection_matrix.pdf"
    png_path = OUTPUT_DIR / "swat_wadi_event_detection_matrix.png"
    figure.savefig(pdf_path, bbox_inches="tight")
    figure.savefig(png_path, dpi=600, bbox_inches="tight")
    plt.close(figure)

    print("SWaT detected totals:", swat_matrix.sum(axis=1).tolist())
    print("WADI detected totals:", wadi_matrix.sum(axis=1).tolist())
    print("Saved:", pdf_path)
    print("Saved:", png_path)


if __name__ == "__main__":
    main()
