
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load classified predictions
INPUT_CSV = "model_agreement_classified.csv"

df = pd.read_csv(INPUT_CSV)

OUTPUT_DIR = "Model_Agreement_Maps"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Categories and styles
categories = {
    "Both models": {"color": "red", "marker": "o"},
    "U-Net only": {"color": "blue", "marker": "s"},
    "ConvNeXt only": {"color": "orange", "marker": "^"},
    "Neither model": {"color": "lightgray", "marker": "."}
}

# Field boundaries
zones = {
    "Southwestern": {
        "lat_min": 10.299,
        "lat_max": 10.306,
        "lon_min": 105.260,
        "lon_max": 105.274
    },
    "Northeastern": {
        "lat_min": 10.360,
        "lat_max": 10.3655,
        "lon_min": 105.418,
        "lon_max": 105.424
    }
}

# Generate separate field maps
for zone_name, bounds in zones.items():

    field = df[
        (df["latitude_unet"].between(bounds["lat_min"], bounds["lat_max"])) &
        (df["longitude_unet"].between(bounds["lon_min"], bounds["lon_max"]))
    ].copy()

    plt.figure(figsize=(10, 8))

    for category, style in categories.items():

        subset = field[field["category"] == category]

        if len(subset) == 0:
            continue

        plt.scatter(
            subset["longitude_unet"],
            subset["latitude_unet"],
            c=style["color"],
            marker=style["marker"],
            label=f"{category} ({len(subset)})",
            s=65 if category == "ConvNeXt only" else 38,
            alpha=0.9,
            edgecolors="black",
            linewidths=0.6,
            zorder=5 if category == "ConvNeXt only" else 2
        )

        # Explicitly annotate the single ConvNeXt-only point
        if category == "ConvNeXt only":
            for _, point in subset.iterrows():
                plt.annotate(
                    "ConvNeXt only",
                    (point["longitude_unet"], point["latitude_unet"]),
                    xytext=(10, 10),
                    textcoords="offset points",
                    fontsize=9,
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="->")
                )

    plt.title(
        f"{zone_name} Field - U-Net vs ConvNeXt Agreement",
        fontsize=14,
        fontweight="bold"
    )

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")

    plt.xlim(bounds["lon_min"], bounds["lon_max"])
    plt.ylim(bounds["lat_min"], bounds["lat_max"])

    plt.legend(title="Prediction Category")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{zone_name.lower()}_agreement_map.png"
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"{zone_name}: {len(field)} images")
    print("Saved:", output_path)

print("\nBoth field agreement maps generated successfully!")
