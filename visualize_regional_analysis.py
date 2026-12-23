
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

if SCRIPT_DIR.name == "Regional_Performance_Analysis":
    DATA_DIR = SCRIPT_DIR
else:
    DATA_DIR = SCRIPT_DIR / "Regional_Performance_Analysis"

OUTPUT_DIR = DATA_DIR / "Charts"
OUTPUT_DIR.mkdir(exist_ok=True)

region = pd.read_csv(DATA_DIR / "regional_performance_summary.csv")
date = pd.read_csv(DATA_DIR / "date_performance_summary.csv")
cluster = pd.read_csv(DATA_DIR / "cluster_performance_summary.csv")

# Exclude unassigned image from geographical comparisons
region = region[
    region["Region"].isin(
        ["Northeastern Field", "Southwestern Field"]
    )
].copy()

# ============================================================
# COMMON CHART FUNCTION
# ============================================================

def grouped_chart(df, category_col, metrics, labels,
                  title, filename, category_labels):

    x = np.arange(len(df))
    width = 0.34

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, metric in enumerate(metrics):

        values = df[metric].values
        positions = x + (i - (len(metrics)-1)/2) * width

        bars = ax.bar(
            positions,
            values,
            width,
            label=labels[i]
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.015,
                f"{value*100:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9
            )

    ax.set_title(title, fontsize=14, pad=18)
    ax.set_ylabel("Score", fontsize=11)
    axis_label = (
    "Geographical Region"
    if category_col == "Region"
    else "Acquisition Period"
    )

    ax.set_xlabel(axis_label, fontsize=11)

    ax.set_xticks(x)
    ax.set_xticklabels(category_labels)

    ax.set_ylim(0, 1.13)
    ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    ax.legend()
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 1. REGIONAL DICE AND IoU
# ============================================================

region_labels = [
    f"{row.Region}\n(n={row.Image_Count})"
    for row in region.itertuples()
]

grouped_chart(
    region,
    "Region",
    ["Mean_Dice", "Mean_IoU"],
    ["Dice", "IoU"],
    "Segmentation Performance by Geographical Region",
    "regional_dice_iou.png",
    region_labels
)


# ============================================================
# 2. REGIONAL PRECISION AND RECALL
# ============================================================

grouped_chart(
    region,
    "Region",
    ["Mean_Precision", "Mean_Recall"],
    ["Precision", "Recall"],
    "Precision and Recall by Geographical Region",
    "regional_precision_recall.png",
    region_labels
)


# ============================================================
# 3. PERFORMANCE BY ACQUISITION DATE
# ============================================================

date_labels = [
    f"{row.Acquisition_Period}\n(n={row.Image_Count})"
    for row in date.itertuples()
]

grouped_chart(
    date,
    "Acquisition_Period",
    ["Mean_Dice", "Mean_IoU"],
    ["Dice", "IoU"],
    "Segmentation Performance by Acquisition Period",
    "date_dice_iou.png",
    date_labels
)


# ============================================================
# 4. DICE SCORE BY GEOGRAPHICAL CLUSTER
# ============================================================

cluster = cluster[cluster["cluster"] != -1].copy()
cluster = cluster.sort_values("cluster")

cluster_labels = [
    f"Cluster {int(row.cluster)}\n(n={row.Image_Count})"
    for row in cluster.itertuples()
]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    cluster_labels,
    cluster["Mean_Dice"]
)

for bar, value in zip(bars, cluster["Mean_Dice"]):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height() + 0.015,
        f"{value*100:.2f}%",
        ha="center",
        va="bottom",
        fontsize=9
    )

ax.set_title("Dice Score by Geographical Cluster", fontsize=14, pad=18)
ax.set_ylabel("Mean Dice Score")
ax.set_xlabel("Geographical Cluster")
ax.set_ylim(0, 1.13)
ax.set_yticks(np.arange(0, 1.01, 0.1))
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "cluster_dice.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)


# ============================================================
# COMPLETION
# ============================================================

print("\nAll improved charts generated successfully!")
print("Output folder:", OUTPUT_DIR)

for file in sorted(OUTPUT_DIR.glob("*.png")):
    print("-", file.name)
