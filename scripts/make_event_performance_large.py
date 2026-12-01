from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parent / "event_performance_large"
OUT.mkdir(exist_ok=True)

methods = ["Autoencoder", "Isolation Forest", "Temporal XGBoost", "Late fusion"]
short_methods = ["Autoencoder", "Isolation Forest", "Temporal XGBoost", "Late fusion"]

rates_swat = np.array([2 / 7, 5 / 7, 2 / 7, 3 / 7])
rates_wadi = np.array([2 / 4, 0 / 4, 1 / 4, 3 / 4])
rate_labels_swat = ["2/7", "5/7", "2/7", "3/7"]
rate_labels_wadi = ["2/4", "0/4", "1/4", "3/4"]

delays_swat = np.array([44.0, 38.0, 200.5, 187.0])
delays_wadi = np.array([33.0, np.nan, 59.0, 25.0])

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

colors = {"SWaT": "#2878B5", "WADI": "#E08B00"}
x = np.arange(len(methods))
width = 0.36

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

# Event coverage
ax = axes[0]
b1 = ax.bar(x - width / 2, rates_swat, width, label="SWaT", color=colors["SWaT"],
            edgecolor="black", linewidth=0.45)
b2 = ax.bar(x + width / 2, rates_wadi, width, label="WADI", color=colors["WADI"],
            edgecolor="black", linewidth=0.45)
for bars, labels in ((b1, rate_labels_swat), (b2, rate_labels_wadi)):
    for bar, label in zip(bars, labels):
        ax.annotate(label, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    va="bottom", fontsize=8.5)
ax.set_title("Detection of temporally unseen attack events")
ax.set_ylabel("Event-detection rate")
ax.set_ylim(0, 0.86)
ax.set_yticks(np.arange(0, 0.81, 0.2))
ax.set_xticks(x, short_methods, rotation=15, ha="right")
ax.legend(frameon=False, ncol=2, loc="upper left")

# Detection delay
ax = axes[1]
b1 = ax.bar(x - width / 2, delays_swat, width, label="SWaT", color=colors["SWaT"],
            edgecolor="black", linewidth=0.45)
wplot = np.nan_to_num(delays_wadi, nan=0.0)
b2 = ax.bar(x + width / 2, wplot, width, label="WADI", color=colors["WADI"],
            edgecolor="black", linewidth=0.45)
for bar, value in zip(b1, delays_swat):
    ax.annotate(f"{value:g} s", (bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 4), textcoords="offset points", ha="center",
                va="bottom", fontsize=8.5)
for i, (bar, value) in enumerate(zip(b2, delays_wadi)):
    label = "N/D" if np.isnan(value) else f"{value:g} s"
    y = 0 if np.isnan(value) else value
    ax.annotate(label, (bar.get_x() + bar.get_width() / 2, y),
                xytext=(0, 5), textcoords="offset points", ha="center",
                va="bottom", fontsize=8.5)
ax.set_title("Detection delay among detected events")
ax.set_ylabel("Median detection delay (s)")
ax.set_ylim(0, 225)
ax.set_yticks(np.arange(0, 226, 50))
ax.set_xticks(x, short_methods, rotation=15, ha="right")
ax.legend(frameon=False, ncol=2, loc="upper left")

for ax in axes:
    ax.grid(axis="y", linestyle="--", alpha=0.28, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.tight_layout(w_pad=2.4)
fig.savefig(OUT / "combined_event_performance_large.pdf", bbox_inches="tight")
fig.savefig(OUT / "combined_event_performance_large.png", dpi=400,
            bbox_inches="tight")
plt.close(fig)

(OUT / "figure13_replacement.tex").write_text(
    "\\begin{figure*}[!htbp]\n"
    "    \\centering\n"
    "    \\includegraphics[width=\\textwidth]{figures/combined_event_performance_large.pdf}\n"
    "    \\caption{Event-level performance on the temporally unseen SWaT and WADI "
    "test events. The left panel reports event-detection rates, with fractions "
    "above the bars indicating detected events relative to the total number of "
    "test events. The right panel reports median detection delays among detected "
    "events. N/D indicates that no delay was calculated because the corresponding "
    "detector identified no event.}\n"
    "    \\label{fig:event-performance}\n"
    "\\end{figure*}\n"
)

print(OUT / "combined_event_performance_large.pdf")
