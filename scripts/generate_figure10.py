import matplotlib.pyplot as plt
import numpy as np


metrics = ["Precision", "Recall", r"$F_1$", "ROC--AUC", "PR--AUC"]
methods = ["AE", "IF", "TXGB", "Late fusion ensemble"]
colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]

values = {
    "SWaT": {
        "AE": [0.8874, 0.1630, 0.2754, 0.9121, 0.5940],
        "IF": [0.3548, 0.2489, 0.2925, 0.6949, 0.2614],
        "TXGB": [0.0846, 0.0382, 0.0527, 0.6206, 0.0797],
        "Late fusion ensemble": [0.1004, 0.0421, 0.0593, 0.6598, 0.1176],
    },
    "WADI": {
        "AE": [0.9003, 0.1529, 0.2615, 0.7040, 0.3870],
        "IF": [0.0000, 0.0000, 0.0000, 0.7198, 0.1403],
        "TXGB": [1.0000, 0.0017, 0.0034, 0.6819, 0.1457],
        "Late fusion ensemble": [0.5499, 0.2240, 0.3184, 0.8390, 0.2735],
    },
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
})

fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), sharey=True)
x = np.arange(len(metrics))
width = 0.19

for ax, (dataset, dataset_values) in zip(axes, values.items()):
    for i, (method, color) in enumerate(zip(methods, colors)):
        offset = (i - 1.5) * width
        ax.bar(x + offset, dataset_values[method], width, label=method, color=color)
    ax.set_title(dataset, pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=18, ha="right")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("Score")
axes[1].legend(ncol=2, loc="upper center", frameon=False)
fig.suptitle("Untouched test-partition detection performance", y=0.98, fontsize=14)
fig.tight_layout(rect=[0.02, 0.02, 1, 0.94], w_pad=1.6)

fig.savefig("figure10_untouched_test_detection_performance.pdf", bbox_inches="tight")
fig.savefig("figure10_untouched_test_detection_performance.png", dpi=300, bbox_inches="tight")
