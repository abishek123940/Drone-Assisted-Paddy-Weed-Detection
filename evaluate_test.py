
import torch
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from convnext_model import ConvNeXtSegmentation

# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RGB_DIR = BASE_DIR / "RGB"
MASK_DIR = BASE_DIR / "Masks"
TEST_LIST = BASE_DIR / "test_list.txt"
MODEL_PATH = BASE_DIR / "models" / "best_convnext_finetuned.pth"

# ==========================================
# SETTINGS
# ==========================================

THRESHOLD = 0.5

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# ImageNet normalization parameters
mean = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

std = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

# ==========================================
# LOAD MODEL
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

print("ConvNeXt model loaded successfully.")
print("Checkpoint epoch:", checkpoint.get("epoch"))
print("Checkpoint best Dice:", checkpoint.get("best_dice"))

# ==========================================
# READ TEST FILENAMES
# ==========================================

with open(TEST_LIST, "r") as file:
    filenames = [
        line.strip()
        for line in file
        if line.strip()
    ]

print("Test images found:", len(filenames))

# ==========================================
# STORE RESULTS
# ==========================================

results = []

total_tp = 0
total_fp = 0
total_fn = 0

total_actual_pixels = 0
total_predicted_pixels = 0

# ==========================================
# EVALUATE TEST IMAGES
# ==========================================

with torch.inference_mode():

    for filename in tqdm(
        filenames,
        desc="Evaluating test images"
    ):

        image_path = RGB_DIR / filename

        mask_filename = Path(filename).stem + ".png"
        mask_path = MASK_DIR / mask_filename

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        # Load image
        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(f"Cannot read image: {filename}")

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Load ground-truth mask
        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if mask is None:
            raise ValueError(f"Cannot read mask: {mask_path}")

        mask = (mask > 127).astype(np.uint8)

        # Resize image
        image = cv2.resize(
            image,
            (512, 384),
            interpolation=cv2.INTER_AREA
        )

        # Resize mask
        mask = cv2.resize(
            mask,
            (512, 384),
            interpolation=cv2.INTER_NEAREST
        )

        actual = mask.astype(np.uint8)

        # ==================================
        # IMAGENET NORMALIZATION
        # ==================================

        image_array = (
            image.astype(np.float32) / 255.0
        )

        image_array = (
            image_array - mean
        ) / std

        input_tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1).unsqueeze(0).to(device)

        # ==================================
        # PREDICTION
        # ==================================

        output = model(input_tensor)

        probability = torch.sigmoid(output)

        prediction = (
            probability > THRESHOLD
        ).cpu().numpy()[0, 0].astype(np.uint8)

        # ==================================
        # METRICS
        # ==================================

        tp = int(
            np.sum(
                (prediction == 1) &
                (actual == 1)
            )
        )

        fp = int(
            np.sum(
                (prediction == 1) &
                (actual == 0)
            )
        )

        fn = int(
            np.sum(
                (prediction == 0) &
                (actual == 1)
            )
        )

        dice = (
            (2 * tp) /
            (2 * tp + fp + fn + 1e-7)
        )

        iou = (
            tp /
            (tp + fp + fn + 1e-7)
        )

        precision = (
            tp /
            (tp + fp + 1e-7)
        )

        recall = (
            tp /
            (tp + fn + 1e-7)
        )

        # Accumulate totals
        total_tp += tp
        total_fp += fp
        total_fn += fn

        total_actual_pixels += int(actual.sum())
        total_predicted_pixels += int(prediction.sum())

        # Store individual image results
        results.append({
            "Image": filename,
            "Dice": dice,
            "IoU": iou,
            "Precision": precision,
            "Recall": recall,
            "Actual_Coverage": actual.mean() * 100,
            "Predicted_Coverage": prediction.mean() * 100
        })

# ==========================================
# OVERALL METRICS
# ==========================================

overall_dice = (
    (2 * total_tp) /
    (2 * total_tp + total_fp + total_fn + 1e-7)
)

overall_iou = (
    total_tp /
    (total_tp + total_fp + total_fn + 1e-7)
)

overall_precision = (
    total_tp /
    (total_tp + total_fp + 1e-7)
)

overall_recall = (
    total_tp /
    (total_tp + total_fn + 1e-7)
)

# ==========================================
# SAVE RESULTS
# ==========================================

df = pd.DataFrame(results)

output_csv = BASE_DIR / "convnext_test_results.csv"

df.to_csv(
    output_csv,
    index=False
)

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== TEST DATASET RESULTS ==========")

print("Images evaluated:", len(df))

print(f"Overall Dice:      {overall_dice:.4f}")
print(f"Overall IoU:       {overall_iou:.4f}")
print(f"Overall Precision: {overall_precision:.4f}")
print(f"Overall Recall:    {overall_recall:.4f}")

print("\n========== MEAN PER-IMAGE RESULTS ==========")

print(
    df[
        ["Dice", "IoU", "Precision", "Recall"]
    ].mean().round(4)
)

print("\n========== COVERAGE ==========")

print(
    "Average actual weed coverage:",
    round(df["Actual_Coverage"].mean(), 2),
    "%"
)

print(
    "Average predicted weed coverage:",
    round(df["Predicted_Coverage"].mean(), 2),
    "%"
)

print("\nSaved:", output_csv)

print("\nTest evaluation completed successfully.")
