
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
    "Fine_Tuned_ConvNeXt":
        BASE_DIR / "models" / "best_convnext_finetuned.pth",

    "Tversky_ConvNeXt":
        BASE_DIR / "models" / "best_convnext_tversky.pth"
}

OUTPUT_DIR = BASE_DIR / "Model_Comparison"
OUTPUT_DIR.mkdir(exist_ok=True)

# ==========================================
# SETTINGS
# ==========================================

THRESHOLD = 0.50
IMAGE_SIZE = (512, 384)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)
print("Threshold:", THRESHOLD)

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
# LOAD TEST FILES
# ==========================================

with open(TEST_LIST, "r") as f:
    filenames = [line.strip() for line in f if line.strip()]

print("Test images:", len(filenames))

# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate_model(model_name, model_path):

    print("\n" + "=" * 55)
    print("Evaluating:", model_name)
    print("=" * 55)

    model = ConvNeXtSegmentation(pretrained=False)

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Checkpoint best Dice:", checkpoint["best_dice"])

    total_tp = 0
    total_fp = 0
    total_fn = 0

    image_results = []

    with torch.inference_mode():

        for filename in tqdm(filenames, desc=model_name):

            image_path = RGB_DIR / filename
            mask_path = MASK_DIR / (
                Path(filename).stem + ".png"
            )

            image = cv2.imread(str(image_path))
            mask = cv2.imread(
                str(mask_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None or mask is None:
                raise FileNotFoundError(
                    f"Missing image or mask: {filename}"
                )

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            image = cv2.resize(
                image,
                IMAGE_SIZE,
                interpolation=cv2.INTER_AREA
            )

            mask = cv2.resize(
                mask,
                IMAGE_SIZE,
                interpolation=cv2.INTER_NEAREST
            )

            actual = (mask > 127).astype(np.uint8)

            image_array = image.astype(np.float32) / 255.0
            image_array = (image_array - mean) / std

            image_tensor = torch.from_numpy(
                image_array
            ).permute(2, 0, 1).unsqueeze(0).to(device)

            logits = model(image_tensor)

            probability = torch.sigmoid(
                logits
            )[0, 0].cpu().numpy()

            prediction = (
                probability > THRESHOLD
            ).astype(np.uint8)

            tp = int(np.sum(
                (prediction == 1) & (actual == 1)
            ))

            fp = int(np.sum(
                (prediction == 1) & (actual == 0)
            ))

            fn = int(np.sum(
                (prediction == 0) & (actual == 1)
            ))

            dice = (2 * tp) / (
                2 * tp + fp + fn + 1e-7
            )

            iou = tp / (
                tp + fp + fn + 1e-7
            )

            precision = tp / (
                tp + fp + 1e-7
            )

            recall = tp / (
                tp + fn + 1e-7
            )

            actual_coverage = (
                np.sum(actual) / actual.size
            ) * 100

            predicted_coverage = (
                np.sum(prediction) / prediction.size
            ) * 100

            total_tp += tp
            total_fp += fp
            total_fn += fn

            image_results.append({
                "Image": filename,
                "Dice": dice,
                "IoU": iou,
                "Precision": precision,
                "Recall": recall,
                "Actual_Coverage": actual_coverage,
                "Predicted_Coverage": predicted_coverage
            })

    del model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    overall_dice = (
        2 * total_tp
    ) / (
        2 * total_tp + total_fp + total_fn + 1e-7
    )

    overall_iou = total_tp / (
        total_tp + total_fp + total_fn + 1e-7
    )

    overall_precision = total_tp / (
        total_tp + total_fp + 1e-7
    )

    overall_recall = total_tp / (
        total_tp + total_fn + 1e-7
    )

    df = pd.DataFrame(image_results)

    summary = {
        "Model": model_name,
        "Overall_Dice": overall_dice,
        "Overall_IoU": overall_iou,
        "Overall_Precision": overall_precision,
        "Overall_Recall": overall_recall,
        "Mean_Image_Dice": df["Dice"].mean(),
        "Mean_Image_IoU": df["IoU"].mean(),
        "Mean_Image_Precision": df["Precision"].mean(),
        "Mean_Image_Recall": df["Recall"].mean(),
        "Actual_Coverage": df["Actual_Coverage"].mean(),
        "Predicted_Coverage": df["Predicted_Coverage"].mean()
    }

    output_csv = OUTPUT_DIR / f"{model_name}_test_results.csv"
    df.to_csv(output_csv, index=False)

    print("\nResults:")
    for key, value in summary.items():
        if key != "Model":
            print(f"{key}: {value:.6f}")

    print("Saved:", output_csv)

    return summary


# ==========================================
# RUN BOTH MODELS
# ==========================================

all_summaries = []

for model_name, model_path in MODELS.items():

    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}"
        )

    summary = evaluate_model(
        model_name,
        model_path
    )

    all_summaries.append(summary)


# ==========================================
# SAVE COMPARISON
# ==========================================

comparison_df = pd.DataFrame(all_summaries)

comparison_path = OUTPUT_DIR / "final_model_comparison.csv"

comparison_df.to_csv(
    comparison_path,
    index=False
)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(
    comparison_df.to_string(index=False)
)

print("\nSaved:", comparison_path)
print("\nBoth models evaluated successfully.")
