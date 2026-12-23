
import os
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------

UNET_CSV = "UNet_Predictions/unet_gps_predictions.csv"
CONVNEXT_CSV = "ConvNeXt_Predictions/convnext_gps_predictions.csv"

OUTPUT_FILE = "model_agreement_gps_map.png"

HOTSPOT_THRESHOLD = 50


# --------------------------------------------------
# 2. LOAD BOTH MODEL PREDICTIONS
# --------------------------------------------------

unet = pd.read_csv(UNET_CSV)
convnext = pd.read_csv(CONVNEXT_CSV)

df = pd.merge(
    unet,
    convnext,
    on="image_filename",
    suffixes=("_unet", "_convnext"),
    validate="one_to_one"
)

print("Matched images:", len(df))


# --------------------------------------------------
# 3. CLASSIFY MODEL AGREEMENT
# --------------------------------------------------

df["unet_hotspot"] = (
    df["weed_coverage_percent_unet"] >= HOTSPOT_THRESHOLD
)

df["convnext_hotspot"] = (
    df["weed_coverage_percent_convnext"] >= HOTSPOT_THRESHOLD
)

def classify(row):
    if row["unet_hotspot"] and row["convnext_hotspot"]:
        return "Both models"
    elif row["unet_hotspot"]:
        return "U-Net only"
    elif row["convnext_hotspot"]:
        return "ConvNeXt only"
    else:
        return "Neither model"

df["category"] = df.apply(classify, axis=1)


# --------------------------------------------------
# 4. CATEGORY SUMMARY
# --------------------------------------------------

print("\n========== MODEL AGREEMENT SUMMARY ==========")

summary = df["category"].value_counts()

for category, count in summary.items():
    print(f"{category}: {count}")


# --------------------------------------------------
# 5. GENERATE COMBINED GPS MAP
# --------------------------------------------------

categories = {
    "Both models": {"color": "red", "marker": "o"},
    "U-Net only": {"color": "blue", "marker": "s"},
    "ConvNeXt only": {"color": "orange", "marker": "^"},
    "Neither model": {"color": "lightgray", "marker": "."}
}

plt.figure(figsize=(12, 9))

for category, style in categories.items():

    subset = df[df["category"] == category]

    plt.scatter(
        subset["longitude_unet"],
        subset["latitude_unet"],
        c=style["color"],
        marker=style["marker"],
        label=f"{category} ({len(subset)})",
        s=35,
        alpha=0.8,
        edgecolors="black" if category != "Neither model" else "none",
        linewidths=0.3
    )

plt.title(
    "GPS-Based Hotspot Agreement: U-Net vs ConvNeXt",
    fontsize=15,
    fontweight="bold"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.legend(title="Prediction Category")
plt.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
plt.close()


# --------------------------------------------------
# 6. SAVE CLASSIFIED DATA
# --------------------------------------------------

df.to_csv("model_agreement_classified.csv", index=False)

print("\nMap saved:", OUTPUT_FILE)
print("Classified data saved: model_agreement_classified.csv")
print("\nMap generation completed successfully!")
