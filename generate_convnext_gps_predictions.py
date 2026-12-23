
import torch
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm

from convnext_model import ConvNeXtSegmentation


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RGB_DIR = BASE_DIR / "RGB"
METADATA_DIR = BASE_DIR / "Metadata"

METADATA_FILE = METADATA_DIR / "image_metadata.csv"
MAPPING_FILE = METADATA_DIR / "filename_mapping.csv"

MODEL_PATH = (
    BASE_DIR / "models" / "best_convnext_finetuned.pth"
)

OUTPUT_DIR = BASE_DIR / "ConvNeXt_Predictions"
MASK_OUTPUT_DIR = OUTPUT_DIR / "Masks"

OUTPUT_DIR.mkdir(exist_ok=True)
MASK_OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. SETTINGS
# ==========================================

THRESHOLD = 0.5

IMAGE_WIDTH = 512
IMAGE_HEIGHT = 384

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# ImageNet normalization
mean = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

std = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


# ==========================================
# 3. LOAD METADATA
# ==========================================

metadata = pd.read_csv(METADATA_FILE)

mapping = pd.read_csv(MAPPING_FILE)

# Keep RGB records only
rgb_metadata = metadata[
    metadata["sensor_type"] == "RGB"
].copy()

print("\nRGB metadata records:", len(rgb_metadata))

# Keep RGB filename mappings only
rgb_mapping = mapping[
    mapping["original_filename"].str.upper().str.endswith(".JPG")
].copy()

print("RGB filename mappings:", len(rgb_mapping))

# Match original filenames
data = pd.merge(
    rgb_metadata,
    rgb_mapping,
    on="original_filename",
    how="inner",
    validate="one_to_one"
)

print("Matched records:", len(data))

if len(data) != 734:
    raise ValueError(
        f"Expected 734 matched RGB records, found {len(data)}"
    )

if data["standardized_filename"].duplicated().any():
    raise ValueError("Duplicate standardized filenames found.")

if data[["latitude", "longitude"]].isna().any().any():
    raise ValueError("Missing GPS coordinates found.")


# ==========================================
# 4. LOAD FINE-TUNED MODEL
# ==========================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model = ConvNeXtSegmentation(pretrained=False)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.to(device)
model.eval()

print("\nFine-tuned ConvNeXt loaded successfully.")
print("Checkpoint epoch:", checkpoint.get("epoch"))


# ==========================================
# 5. GENERATE PREDICTIONS
# ==========================================

results = []

with torch.inference_mode():

    for _, row in tqdm(
        data.iterrows(),
        total=len(data),
        desc="Generating weed predictions"
    ):

        filename = row["standardized_filename"]

        image_path = RGB_DIR / filename

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        # Load image
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Cannot read image: {filename}"
            )

        original_height, original_width = image.shape[:2]

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Resize
        resized = cv2.resize(
            image,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            interpolation=cv2.INTER_AREA
        )

        # Normalize
        image_array = (
            resized.astype(np.float32) / 255.0
        )

        image_array = (
            image_array - mean
        ) / std

        input_tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1).unsqueeze(0).to(device)

        # Model prediction
        output = model(input_tensor)

        probability = torch.sigmoid(output)

        prediction = (
            probability > THRESHOLD
        ).cpu().numpy()[0, 0].astype(np.uint8)

        # Weed coverage
        weed_pixels = int(prediction.sum())

        total_pixels = prediction.size

        weed_coverage = (
            weed_pixels / total_pixels
        ) * 100

        # Save full-resolution binary mask
        full_mask = cv2.resize(
            prediction,
            (original_width, original_height),
            interpolation=cv2.INTER_NEAREST
        )

        mask_filename = Path(filename).stem + "_mask.png"

        cv2.imwrite(
            str(MASK_OUTPUT_DIR / mask_filename),
            full_mask * 255
        )

        # Store GPS and prediction information
        results.append({

            "original_filename": row["original_filename"],

            "image_filename": filename,

            "latitude": float(row["latitude"]),

            "longitude": float(row["longitude"]),

            "altitude": row["altitude"],

            "acquisition_date": row["acquisition_date"],

            "time": row["time"],

            "camera_model": row["camera_model"],

            "weed_pixels": weed_pixels,

            "total_pixels": total_pixels,

            "weed_coverage_percent": weed_coverage,

            "mask_filename": mask_filename

        })


# ==========================================
# 6. SAVE GPS PREDICTIONS
# ==========================================

results_df = pd.DataFrame(results)

output_csv = (
    OUTPUT_DIR / "convnext_gps_predictions.csv"
)

results_df.to_csv(
    output_csv,
    index=False
)


# ==========================================
# 7. GENERATE COVERAGE SUMMARY
# ==========================================

summary = pd.DataFrame({

    "Metric": [
        "Total RGB images",
        "Average weed coverage (%)",
        "Minimum weed coverage (%)",
        "Maximum weed coverage (%)",
        "Total GPS matched images"
    ],

    "Value": [
        len(results_df),
        results_df["weed_coverage_percent"].mean(),
        results_df["weed_coverage_percent"].min(),
        results_df["weed_coverage_percent"].max(),
        results_df[["latitude", "longitude"]].dropna().shape[0]
    ]

})

summary.to_csv(
    OUTPUT_DIR / "weed_coverage_summary.csv",
    index=False
)


# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\n========== CONVNEXT GPS RESULTS ==========")

print("Images processed:", len(results_df))

print(
    "Average weed coverage:",
    round(results_df["weed_coverage_percent"].mean(), 2),
    "%"
)

print(
    "Minimum weed coverage:",
    round(results_df["weed_coverage_percent"].min(), 2),
    "%"
)

print(
    "Maximum weed coverage:",
    round(results_df["weed_coverage_percent"].max(), 2),
    "%"
)

print(
    "GPS matched:",
    results_df[["latitude", "longitude"]].dropna().shape[0]
)

print("\nSaved prediction CSV:", output_csv)

print(
    "Saved coverage summary:",
    OUTPUT_DIR / "weed_coverage_summary.csv"
)

print(
    "Saved prediction masks:",
    MASK_OUTPUT_DIR
)

print("\nPrediction and GPS generation completed!")
