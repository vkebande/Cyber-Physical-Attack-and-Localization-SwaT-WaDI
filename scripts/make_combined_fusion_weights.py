from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent / "combined_fusion_weights"
OUT.mkdir(exist_ok=True)

detectors = ["Autoencoder", "Isolation Forest", "Temporal XGBoost"]
swat = np.array([0.00, 0.90, 0.10])
wadi = np.array([0.60, 0.10, 0.30])

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8,
    "legend.fontsize": 8.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

x = np.arange(len(detectors))
width = 0.34

fig, ax = plt.subplots(figsize=(6.5, 3.2))
bars_swat = ax.bar(
    x - width / 2,
    swat,
    width,
    label="SWaT",
    color="#1f77b4",
    edgecolor="black",
    linewidth=0.45,
)
bars_wadi = ax.bar(
    x + width / 2,
    wadi,
    width,
    label="WADI",
    color="#d98c00",
    edgecolor="black",
    linewidth=0.45,
)

for bars in (bars_swat, bars_wadi):
    for bar in bars:
        value = bar.get_height()
        ax.annotate(
            f"{value:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 4 if value > 0 else 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

ax.set_ylabel("Validation-selected fusion weight")
ax.set_xticks(x, detectors)
ax.set_ylim(0, 1.02)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.grid(axis="y", linestyle="--", alpha=0.28, linewidth=0.6)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, ncol=2, loc="upper right")
fig.tight_layout()

fig.savefig(OUT / "combined_fusion_weights.pdf", bbox_inches="tight")
fig.savefig(OUT / "combined_fusion_weights.png", dpi=400, bbox_inches="tight")
plt.close(fig)

(OUT / "figure9_replacement.tex").write_text(
    "The validation-selected weights differed substantially across the two "
    "datasets, as shown in Figure~\\ref{fig:fusion-weights}. SWaT assigned "
    "0.90 to Isolation Forest, 0.10 to temporal XGBoost, and zero to the "
    "autoencoder. In contrast, WADI assigned weights of 0.60, 0.10, and "
    "0.30 to the autoencoder, Isolation Forest, and temporal XGBoost, "
    "respectively. These configurations indicate that detector "
    "complementarity was dataset-specific and were frozen before test "
    "evaluation.\n\n"
    "\\begin{figure}[!htbp]\n"
    "    \\centering\n"
    "    \\includegraphics[width=0.78\\textwidth]{figures/combined_fusion_weights.pdf}\n"
    "    \\caption{Validation-selected late-fusion weights for SWaT and WADI. "
    "SWaT was dominated by Isolation Forest, whereas the WADI configuration "
    "retained contributions from all three detectors, demonstrating "
    "dataset-specific detector complementarity.}\n"
    "    \\label{fig:fusion-weights}\n"
    "\\end{figure}\n"
)

print(OUT / "combined_fusion_weights.pdf")
