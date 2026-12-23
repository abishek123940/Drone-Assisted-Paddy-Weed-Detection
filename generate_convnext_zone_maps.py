
import os
import pandas as pd
import matplotlib.pyplot as plt

INPUT = "ConvNeXt_Predictions/convnext_gps_clustered.csv"
OUTPUT = "ConvNeXt_Predictions"

df = pd.read_csv(INPUT)

# Geographic zones identified from GPS coordinates
zones = {
    "Southwestern Field": {
        "lat_min": 10.299,
        "lat_max": 10.306,
        "lon_min": 105.260,
        "lon_max": 105.274
    },
    "Northeastern Field": {
        "lat_min": 10.360,
        "lat_max": 10.365,
        "lon_min": 105.418,
        "lon_max": 105.424
    }
}

for zone_name, bounds in zones.items():

    zone_df = df[
        (df["latitude"] >= bounds["lat_min"]) &
        (df["latitude"] <= bounds["lat_max"]) &
        (df["longitude"] >= bounds["lon_min"]) &
        (df["longitude"] <= bounds["lon_max"])
    ].copy()

    if zone_df.empty:
        print("No GPS records found for:", zone_name)
        continue

    plt.figure(figsize=(10, 8))

    scatter = plt.scatter(
        zone_df["longitude"],
        zone_df["latitude"],
        c=zone_df["weed_coverage_percent"],
        cmap="RdYlGn_r",
        s=55,
        alpha=0.9,
        edgecolors="black",
        linewidths=0.3
    )

    plt.colorbar(
        scatter,
        label="Predicted Weed Coverage (%)"
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(
        f"ConvNeXt Weed Distribution - {zone_name}"
    )

    plt.xlim(bounds["lon_min"], bounds["lon_max"])
    plt.ylim(bounds["lat_min"], bounds["lat_max"])

    plt.grid(alpha=0.25)
    plt.tight_layout()

    filename = (
        zone_name.lower().replace(" ", "_")
        + "_convnext_map.png"
    )

    plt.savefig(
        os.path.join(OUTPUT, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"\n{zone_name}: {len(zone_df)} images"
    )

    print(
        "Average predicted weed coverage:",
        round(zone_df["weed_coverage_percent"].mean(), 2),
        "%"
    )

print("\nSeparate field-zone maps generated.")
