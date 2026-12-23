
import pandas as pd
from pathlib import Path

# ============================================================
# 1. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

TEST_RESULTS = BASE_DIR / "fine_tuned_test_results.csv"

FILENAME_MAPPING = (
    BASE_DIR / "Metadata" / "filename_mapping.csv"
)

GPS_DATA = (
    BASE_DIR / "ConvNeXt_Predictions"
    / "convnext_gps_clustered.csv"
)

OUTPUT_DIR = BASE_DIR / "Regional_Performance_Analysis"
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading evaluation, filename mapping and GPS data...")

test = pd.read_csv(TEST_RESULTS)
mapping = pd.read_csv(FILENAME_MAPPING)
gps = pd.read_csv(GPS_DATA)

print("Test images:", len(test))
print("Filename mappings:", len(mapping))
print("GPS records:", len(gps))


# ============================================================
# 3. CLEAN FILENAMES
# ============================================================

for df, column in [
    (test, "Image"),
    (mapping, "standardized_filename"),
    (mapping, "original_filename"),
    (gps, "original_filename")
]:
    df[column] = df[column].astype(str).str.strip()


# ============================================================
# 4. MAP STANDARDIZED FILENAMES TO ORIGINAL FILENAMES
# ============================================================

mapping_rgb = mapping[
    mapping["standardized_filename"].str.endswith(".JPG")
].copy()

mapping_rgb = mapping_rgb.drop_duplicates(
    subset=["standardized_filename"]
)

merged = test.merge(
    mapping_rgb,
    left_on="Image",
    right_on="standardized_filename",
    how="left",
    validate="one_to_one"
)

matched_mapping = merged["original_filename"].notna().sum()

print("\nFilename mapping matches:", matched_mapping)

if matched_mapping != len(test):
    missing = merged.loc[
        merged["original_filename"].isna(), "Image"
    ]

    print("\nUnmatched test images:")
    print(missing.to_string(index=False))

    raise ValueError(
        "Some test images could not be mapped. "
        "Stopping to avoid incorrect regional results."
    )


# ============================================================
# 5. JOIN GPS AND CLUSTER INFORMATION
# ============================================================

gps = gps.drop_duplicates(
    subset=["original_filename"]
)

merged = merged.merge(
    gps[
        [
            "original_filename",
            "latitude",
            "longitude",
            "acquisition_date",
            "weed_coverage_percent",
            "cluster"
        ]
    ],
    on="original_filename",
    how="left",
    validate="one_to_one"
)

gps_matches = merged["latitude"].notna().sum()

print("GPS matches:", gps_matches)

if gps_matches != len(test):
    missing = merged.loc[
        merged["latitude"].isna(), "Image"
    ]

    print("\nImages without GPS information:")
    print(missing.to_string(index=False))

    raise ValueError(
        "Some test images have no GPS information."
    )


# ============================================================
# 6. ASSIGN GEOGRAPHICAL REGIONS
# ============================================================

# ============================================================
# 6. ASSIGN GEOGRAPHICAL REGIONS
# ============================================================

def assign_region(cluster):

    if pd.isna(cluster):
        return "Missing Cluster"

    cluster = int(cluster)

    if cluster in [0, 1, 2]:
        return "Southwestern Field"

    elif cluster in [3, 4]:
        return "Northeastern Field"

    elif cluster == -1:
        return "Noise / Unassigned"

    else:
        return "Unknown"


merged["Region"] = merged["cluster"].apply(assign_region)

if (merged["Region"] == "Unknown").any():
    raise ValueError("Unexpected cluster values found.")

print("\nRegion distribution:")
print(merged["Region"].value_counts().to_string())
# ============================================================
# 7. CLEAN ACQUISITION DATES
# ============================================================

merged["acquisition_date"] = pd.to_datetime(
    merged["acquisition_date"],
    errors="coerce"
)

if merged["acquisition_date"].isna().any():
    raise ValueError("Some acquisition dates are missing.")

merged["Acquisition_Period"] = (
    merged["acquisition_date"].dt.strftime("%Y-%m")
)


# ============================================================
# 8. SELECT PERFORMANCE METRICS
# ============================================================

metrics = [
    "Dice",
    "IoU",
    "Precision",
    "Recall",
    "Actual_Coverage",
    "Predicted_Coverage"
]

for column in metrics:
    merged[column] = pd.to_numeric(
        merged[column],
        errors="coerce"
    )

if merged[metrics].isna().any().any():
    raise ValueError("Missing or invalid evaluation metrics.")


# ============================================================
# 9. SAVE IMAGE-LEVEL COMBINED DATA
# ============================================================

combined_path = (
    OUTPUT_DIR / "test_images_with_region_and_gps.csv"
)

merged.to_csv(combined_path, index=False)


# ============================================================
# 10. PERFORMANCE BY GEOGRAPHICAL REGION
# ============================================================

region_summary = (
    merged.groupby("Region")
    .agg(
        Image_Count=("Image", "count"),
        Mean_Dice=("Dice", "mean"),
        Mean_IoU=("IoU", "mean"),
        Mean_Precision=("Precision", "mean"),
        Mean_Recall=("Recall", "mean"),
        Mean_Actual_Coverage=("Actual_Coverage", "mean"),
        Mean_Predicted_Coverage=("Predicted_Coverage", "mean")
    )
    .reset_index()
)

region_summary.to_csv(
    OUTPUT_DIR / "regional_performance_summary.csv",
    index=False
)


# ============================================================
# 11. PERFORMANCE BY ACQUISITION DATE
# ============================================================

date_summary = (
    merged.groupby("Acquisition_Period")
    .agg(
        Image_Count=("Image", "count"),
        Mean_Dice=("Dice", "mean"),
        Mean_IoU=("IoU", "mean"),
        Mean_Precision=("Precision", "mean"),
        Mean_Recall=("Recall", "mean"),
        Mean_Actual_Coverage=("Actual_Coverage", "mean"),
        Mean_Predicted_Coverage=("Predicted_Coverage", "mean")
    )
    .reset_index()
)

date_summary.to_csv(
    OUTPUT_DIR / "date_performance_summary.csv",
    index=False
)


# ============================================================
# 12. PERFORMANCE BY REGION AND ACQUISITION DATE
# ============================================================

region_date_summary = (
    merged.groupby(
        ["Region", "Acquisition_Period"]
    )
    .agg(
        Image_Count=("Image", "count"),
        Mean_Dice=("Dice", "mean"),
        Mean_IoU=("IoU", "mean"),
        Mean_Precision=("Precision", "mean"),
        Mean_Recall=("Recall", "mean"),
        Mean_Actual_Coverage=("Actual_Coverage", "mean"),
        Mean_Predicted_Coverage=("Predicted_Coverage", "mean")
    )
    .reset_index()
)

region_date_summary.to_csv(
    OUTPUT_DIR / "region_date_performance_summary.csv",
    index=False
)


# ============================================================
# 13. PERFORMANCE BY INDIVIDUAL CLUSTER
# ============================================================

cluster_summary = (
    merged.groupby(["cluster", "Region"])
    .agg(
        Image_Count=("Image", "count"),
        Mean_Dice=("Dice", "mean"),
        Mean_IoU=("IoU", "mean"),
        Mean_Precision=("Precision", "mean"),
        Mean_Recall=("Recall", "mean"),
        Mean_Actual_Coverage=("Actual_Coverage", "mean"),
        Mean_Predicted_Coverage=("Predicted_Coverage", "mean")
    )
    .reset_index()
)

cluster_summary.to_csv(
    OUTPUT_DIR / "cluster_performance_summary.csv",
    index=False
)


# ============================================================
# 14. PRINT RESULTS
# ============================================================

print("\n" + "=" * 65)
print("REGIONAL PERFORMANCE ANALYSIS")
print("=" * 65)

print("\n1. PERFORMANCE BY REGION")
print(region_summary.round(4).to_string(index=False))

print("\n2. PERFORMANCE BY ACQUISITION DATE")
print(date_summary.round(4).to_string(index=False))

print("\n3. PERFORMANCE BY REGION AND DATE")
print(region_date_summary.round(4).to_string(index=False))

print("\n4. PERFORMANCE BY CLUSTER")
print(cluster_summary.round(4).to_string(index=False))

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED")
print("=" * 65)

print("\nTotal test images matched:", len(merged))
print("Output folder:", OUTPUT_DIR)

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print("-", file.name)
