
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

INPUT_CSV = "ConvNeXt_Predictions/convnext_gps_predictions.csv"
OUTPUT_DIR = "ConvNeXt_Predictions"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# DBSCAN settings
EARTH_RADIUS_METRES = 6371000
EPS_METRES = 25
MIN_SAMPLES = 5


# --------------------------------------------------
# 2. LOAD GPS PREDICTIONS
# --------------------------------------------------

df = pd.read_csv(INPUT_CSV)

required_columns = [
    "latitude",
    "longitude",
    "weed_coverage_percent"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

df = df.dropna(subset=required_columns).copy()

print("\n========== CONVNEXT GPS MAPPING ==========")
print("Valid GPS records:", len(df))


# --------------------------------------------------
# 3. DBSCAN SPATIAL CLUSTERING
# --------------------------------------------------

coordinates = np.radians(
    df[["latitude", "longitude"]].values
)

eps_radians = EPS_METRES / EARTH_RADIUS_METRES

clustering = DBSCAN(
    eps=eps_radians,
    min_samples=MIN_SAMPLES,
    metric="haversine",
    algorithm="ball_tree"
)

df["cluster"] = clustering.fit_predict(coordinates)

number_of_clusters = len(
    set(df["cluster"]) - {-1}
)

noise_count = int((df["cluster"] == -1).sum())

print("\n========== CLUSTERING RESULTS ==========")
print("Number of spatial clusters:", number_of_clusters)
print("Noise points:", noise_count)
print("Neighbourhood distance:", EPS_METRES, "metres")
print("Minimum samples:", MIN_SAMPLES)


# --------------------------------------------------
# 4. CLUSTER SUMMARY
# --------------------------------------------------

clustered_df = df[df["cluster"] != -1]

if len(clustered_df) > 0:
    summary = clustered_df.groupby("cluster").agg(
        image_count=("cluster", "count"),
        average_weed_coverage=("weed_coverage_percent", "mean"),
        minimum_weed_coverage=("weed_coverage_percent", "min"),
        maximum_weed_coverage=("weed_coverage_percent", "max"),
        latitude_min=("latitude", "min"),
        latitude_max=("latitude", "max"),
        longitude_min=("longitude", "min"),
        longitude_max=("longitude", "max")
    ).reset_index()

    summary["average_weed_coverage"] = (
        summary["average_weed_coverage"].round(2)
    )

    summary["minimum_weed_coverage"] = (
        summary["minimum_weed_coverage"].round(2)
    )

    summary["maximum_weed_coverage"] = (
        summary["maximum_weed_coverage"].round(2)
    )

    summary.to_csv(
        os.path.join(OUTPUT_DIR, "convnext_cluster_summary.csv"),
        index=False
    )

    print("\n========== CLUSTER COVERAGE SUMMARY ==========")
    print(summary.to_string(index=False))

else:
    print("\nNo clusters were found. Review DBSCAN settings.")


# Save predictions with cluster labels
df.to_csv(
    os.path.join(OUTPUT_DIR, "convnext_gps_clustered.csv"),
    index=False
)


# --------------------------------------------------
# 5. GPS WEED DISTRIBUTION MAP
# --------------------------------------------------

plt.figure(figsize=(11, 8))

scatter = plt.scatter(
    df["longitude"],
    df["latitude"],
    c=df["weed_coverage_percent"],
    cmap="RdYlGn_r",
    s=28,
    alpha=0.85,
    edgecolors="black",
    linewidths=0.2
)

plt.colorbar(
    scatter,
    label="Predicted Weed Coverage (%)"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("ConvNeXt Predicted Weed Distribution")

plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "convnext_gps_weed_distribution.png"
    ),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 6. GPS WEED COVERAGE HEATMAP
# --------------------------------------------------

plt.figure(figsize=(11, 8))

heatmap = plt.hexbin(
    df["longitude"],
    df["latitude"],
    C=df["weed_coverage_percent"],
    reduce_C_function=np.mean,
    gridsize=35,
    mincnt=1,
    cmap="YlOrRd"
)

plt.colorbar(
    heatmap,
    label="Average Predicted Weed Coverage (%)"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("ConvNeXt Spatial Weed Coverage Heatmap")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "convnext_weed_coverage_heatmap.png"
    ),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 7. SPATIAL CLUSTER MAP
# --------------------------------------------------

plt.figure(figsize=(11, 8))

scatter = plt.scatter(
    df["longitude"],
    df["latitude"],
    c=df["cluster"],
    cmap="tab10",
    s=30,
    alpha=0.85,
    edgecolors="black",
    linewidths=0.2
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("ConvNeXt GPS-Based Spatial Clusters")

plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "convnext_gps_clusters.png"
    ),
    dpi=300
)

plt.close()


# --------------------------------------------------
# 8. FINAL SUMMARY
# --------------------------------------------------

print("\n========== FINAL SUMMARY ==========")
print("Images mapped:", len(df))
print("Spatial clusters:", number_of_clusters)
print("Noise points:", noise_count)

print(
    "Average predicted weed coverage:",
    round(df["weed_coverage_percent"].mean(), 2),
    "%"
)

print("\nGenerated files:")
print("- convnext_gps_weed_distribution.png")
print("- convnext_weed_coverage_heatmap.png")
print("- convnext_gps_clusters.png")
print("- convnext_cluster_summary.csv")
print("- convnext_gps_clustered.csv")

print("\nConvNeXt GPS mapping completed!")
