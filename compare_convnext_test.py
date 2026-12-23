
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

MODELS = {
    "Original": BASE_DIR / "models" / "best_convnext_model.pth",
    "Fine_Tuned": BASE_DIR / "models" / "best_convnext_finetuned.pth"
}

# ==========================================
# SETTINGS
# ==========================================

THRESHOLD = 0.5
IMAGE_SIZE = (512, 384)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ==========================================
# LOAD TEST FILENAMES
# ==========================================

with open(TEST_LIST, "r") as file:
    filenames = [line.strip() for line in file if line.strip()]

print("Test images:", len(filenames))


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate_model(model_path, model_name):

    print(f"\nEvaluating: {model_name}")

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model = ConvNeXtSegmentation(pretrained=False)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    print("Checkpoint loaded.")
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Checkpoint best Dice:", checkpoint.get("best_dice"))

    results = []

    total_tp = 0
    total_fp = 0
    total_fn = 0

    total_actual_pixels = 0
    total_predicted_pixels = 0

    # ======================================
    # EVALUATE TEST IMAGES
    # ======================================

    with torch.inference_mode():

        for filename in tqdm(filenames, desc=model_name):

            image_path = RGB_DIR / filename
            mask_path = MASK_DIR / (Path(filename).stem + ".png")

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

            image = cv2.imread(str(image_path))

            mask = cv2.imread(
                str(mask_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                raise ValueError(f"Cannot read image: {image_path}")

            if mask is None:
                raise ValueError(f"Cannot read mask: {mask_path}")

            # Convert image to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Binary ground-truth mask
            mask = (mask > 127).astype(np.uint8)

            # Resize image
            image = cv2.resize(
                image,
                IMAGE_SIZE,
                interpolation=cv2.INTER_AREA
            )

            # Resize mask
            mask = cv2.resize(
                mask,
                IMAGE_SIZE,
                interpolation=cv2.INTER_NEAREST
            )

            actual = mask.astype(np.uint8)

            # ==================================
            # IMAGENET NORMALIZATION
            # ==================================

            image_array = image.astype(np.float32) / 255.0
            image_array = (image_array - mean) / std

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

            tp = int(np.sum((prediction == 1) & (actual == 1)))
            fp = int(np.sum((prediction == 1) & (actual == 0)))
            fn = int(np.sum((prediction == 0) & (actual == 1)))

            dice = (2 * tp) / (2 * tp + fp + fn + 1e-7)
            iou = tp / (tp + fp + fn + 1e-7)
            precision = tp / (tp + fp + 1e-7)
            recall = tp / (tp + fn + 1e-7)

            total_tp += tp
            total_fp += fp
            total_fn += fn

            total_actual_pixels += int(actual.sum())
            total_predicted_pixels += int(prediction.sum())

            results.append({
                "Image": filename,
                "Dice": dice,
                "IoU": iou,
                "Precision": precision,
                "Recall": recall,
                "Actual_Coverage": actual.mean() * 100,
                "Predicted_Coverage": prediction.mean() * 100
            })

    # ======================================
    # CREATE RESULTS DATAFRAME
    # ======================================

    df = pd.DataFrame(results)

    # ======================================
    # OVERALL METRICS
    # ======================================

    overall = {
        "Model": model_name,

        "Checkpoint_Epoch": checkpoint.get("epoch"),
        "Checkpoint_Best_Dice": checkpoint.get("best_dice"),

        "Overall_Dice": (2 * total_tp) /
                        (2 * total_tp + total_fp + total_fn + 1e-7),

        "Overall_IoU": total_tp /
                       (total_tp + total_fp + total_fn + 1e-7),

        "Overall_Precision": total_tp /
                             (total_tp + total_fp + 1e-7),

        "Overall_Recall": total_tp /
                          (total_tp + total_fn + 1e-7),

        "Mean_Image_Dice": df["Dice"].mean(),
        "Mean_Image_IoU": df["IoU"].mean(),
        "Mean_Image_Precision": df["Precision"].mean(),
        "Mean_Image_Recall": df["Recall"].mean(),

        "Actual_Coverage": df["Actual_Coverage"].mean(),
        "Predicted_Coverage": df["Predicted_Coverage"].mean()
    }

    # ======================================
    # SAVE INDIVIDUAL RESULTS
    # ======================================

    output_csv = BASE_DIR / f"{model_name.lower()}_test_results.csv"

    df.to_csv(
        output_csv,
        index=False
    )

    print("Saved individual results:", output_csv)

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return overall


# ==========================================
# RUN BOTH MODELS
# ==========================================

summary = []

for model_name, model_path in MODELS.items():

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    result = evaluate_model(model_path, model_name)

    summary.append(result)


# ==========================================
# SAVE FINAL COMPARISON
# ==========================================

comparison = pd.DataFrame(summary)

comparison_csv = BASE_DIR / "convnext_model_comparison.csv"

comparison.to_csv(
    comparison_csv,
    index=False
)


# ==========================================
# DISPLAY FINAL RESULTS
# ==========================================

print("\n========== FINAL TEST COMPARISON ==========")

print(
    comparison.round(4).to_string(index=False)
)

print("\nSaved comparison:")
print(comparison_csv)

print("\nComparison completed successfully.")
