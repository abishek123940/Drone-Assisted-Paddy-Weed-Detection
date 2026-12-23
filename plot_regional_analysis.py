import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "Regional_Performance_Analysis"
OUTPUT_DIR = RESULT_DIR / "Regional_Graphs"

OUTPUT_DIR.mkdir(exist_ok=True)

# ==========================================
# LOAD CSV FILES
# ==========================================

region = pd.read_csv(
    RESULT_DIR / "regional_performance_summary.csv"
)

date = pd.read_csv(
    RESULT_DIR / "date_performance_summary.csv"
)

cluster = pd.read_csv(
    RESULT_DIR / "cluster_performance_summary.csv"
)

# ==========================================
# GRAPH 1: REGION-WISE DICE
# ==========================================

region_plot = region[
    region["Region"].isin([
        "Southwestern Field",
        "Northeastern Field"
    ])
]

plt.figure(figsize=(9, 6))

plt.bar(
    region_plot["Region"],
    region_plot["Mean_Dice"] * 100
)

plt.ylabel("Mean Dice Score (%)")
plt.xlabel("Geographical Region")
plt.title("ConvNeXt Regional Segmentation Performance")
plt.ylim(0, 100)

for i, value in enumerate(region_plot["Mean_Dice"] * 100):
    plt.text(i, value + 1, f"{value:.2f}%", ha="center")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_region_dice.png", dpi=300)
plt.close()

# ==========================================
# GRAPH 2: DATE-WISE DICE
# ==========================================

plt.figure(figsize=(9, 6))

plt.bar(
    date["Acquisition_Period"],
    date["Mean_Dice"] * 100
)

plt.ylabel("Mean Dice Score (%)")
plt.xlabel("Acquisition Period")
plt.title("ConvNeXt Performance by Acquisition Date")
plt.ylim(0, 100)

for i, value in enumerate(date["Mean_Dice"] * 100):
    plt.text(i, value + 1, f"{value:.2f}%", ha="center")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_date_dice.png", dpi=300)
plt.close()

# ==========================================
# GRAPH 3: CLUSTER-WISE DICE
# ==========================================

cluster_plot = cluster[
    cluster["cluster"] != -1
]

plt.figure(figsize=(9, 6))

plt.bar(
    cluster_plot["cluster"].astype(str),
    cluster_plot["Mean_Dice"] * 100
)

plt.xlabel("GPS Cluster")
plt.ylabel("Mean Dice Score (%)")
plt.title("ConvNeXt Performance Across GPS Clusters")
plt.ylim(0, 100)

for i, value in enumerate(cluster_plot["Mean_Dice"] * 100):
    plt.text(i, value + 1, f"{value:.2f}%", ha="center")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_cluster_dice.png", dpi=300)
plt.close()

# ==========================================
# GRAPH 4: REGION-WISE IMAGE COUNT
# ==========================================

plt.figure(figsize=(9, 6))

plt.bar(
    region_plot["Region"],
    region_plot["Image_Count"]
)

plt.ylabel("Number of Test Images")
plt.xlabel("Geographical Region")
plt.title("Test Image Distribution Across Regions")

for i, value in enumerate(region_plot["Image_Count"]):
    plt.text(i, value + 1, str(value), ha="center")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_region_image_count.png", dpi=300)
plt.close()

print("\n======================================")
print("REGIONAL GRAPHS GENERATED SUCCESSFULLY")
print("======================================")

print(f"\nOutput folder: {OUTPUT_DIR}")

for file in sorted(OUTPUT_DIR.glob("*.png")):
    print("-", file.name)