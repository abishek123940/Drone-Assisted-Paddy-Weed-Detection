
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors

CSV_PATH = "ConvNeXt_Predictions/convnext_gps_predictions.csv"

df = pd.read_csv(CSV_PATH)

# Remove records with missing GPS coordinates
df = df.dropna(subset=["latitude", "longitude"]).copy()

print("\n========== GPS DATA INSPECTION ==========")
print("Total GPS records:", len(df))

print("\nLatitude range:")
print("Minimum:", df["latitude"].min())
print("Maximum:", df["latitude"].max())

print("\nLongitude range:")
print("Minimum:", df["longitude"].min())
print("Maximum:", df["longitude"].max())

# Calculate distance to each point's nearest other point
coordinates = np.radians(df[["latitude", "longitude"]].values)

neighbours = NearestNeighbors(
    n_neighbors=2,
    metric="haversine",
    algorithm="ball_tree"
)

neighbours.fit(coordinates)
distances, _ = neighbours.kneighbors(coordinates)

# Convert radians to metres
nearest_distances = distances[:, 1] * 6371000

print("\nNearest-neighbour GPS distance (metres):")
print("Minimum:", round(np.min(nearest_distances), 2))
print("Median:", round(np.median(nearest_distances), 2))
print("75th percentile:", round(np.percentile(nearest_distances, 75), 2))
print("Maximum:", round(np.max(nearest_distances), 2))

print("\nWeed coverage statistics:")
print(df["weed_coverage_percent"].describe())

print("\nGPS inspection completed.")
