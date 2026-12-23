
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from convnext_model import ConvNeXtSegmentation


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "RGB"
MASK_DIR = BASE_DIR / "Masks"

MODEL_PATH = BASE_DIR / "models" / "best_convnext_finetuned.pth"
TEST_LIST = BASE_DIR / "test_list.txt"

# Separate folder: does not overwrite worst-case results
OUTPUT_DIR = BASE_DIR / "Visual_Representative_Results"


# ============================================================
# 2. SETTINGS
# ============================================================

IMAGE_SIZE = (512, 384)  # width, height
THRESHOLD = 0.50
NUM_IMAGES = 10
RANDOM_SEED = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# 3. CHECK REQUIRED FILES
# ============================================================

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"RGB folder not found: {IMAGE_DIR}")

if not MASK_DIR.exists():
    raise FileNotFoundError(f"Masks folder not found: {MASK_DIR}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

if not TEST_LIST.exists():
    raise FileNotFoundError(f"Test list not found: {TEST_LIST}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Using device:", device)


# ============================================================
# 4. LOAD TEST IMAGE FILENAMES
# ============================================================

with open(TEST_LIST, "r", encoding="utf-8") as file:
    filenames = [
        Path(line.strip()).name
        for line in file
        if line.strip()
    ]

if not filenames:
    raise ValueError("No filenames found in test_list.txt")

selected_filenames = random.sample(
    filenames,
    min(NUM_IMAGES, len(filenames))
)

print("\nTotal test images:", len(filenames))
print("Selected representative images:", len(selected_filenames))


# ============================================================
# 5. LOAD CONVNEXT MODEL
# ============================================================

model = ConvNeXtSegmentation().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\nFine-tuned ConvNeXt loaded successfully.")

if "epoch" in checkpoint:
    print("Checkpoint epoch:", checkpoint["epoch"])

if "best_dice" in checkpoint:
    print("Checkpoint best Dice:", checkpoint["best_dice"])


# ============================================================
# 6. IMAGE AND MASK HELPERS
# ============================================================

def find_matching_file(folder, filename):
    """
    Find a file using its exact filename or matching filename stem.
    """

    exact_path = folder / filename

    if exact_path.exists():
        return exact_path

    stem = Path(filename).stem

    matches = [
        path for path in folder.iterdir()
        if path.is_file() and path.stem == stem
    ]

    if not matches:
        raise FileNotFoundError(
            f"No matching file found for {filename} in {folder}"
        )

    return matches[0]


def load_image(image_path):
    """
    Load RGB image and apply model preprocessing.
    """

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    original_image = image.copy()

    resized = cv2.resize(
        image,
        IMAGE_SIZE,
        interpolation=cv2.INTER_LINEAR
    )

    resized = resized.astype(np.float32) / 255.0

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    normalized = (resized - mean) / std

    tensor = torch.from_numpy(
        normalized.transpose(2, 0, 1)
    ).float().unsqueeze(0)

    return original_image, tensor


def load_mask(mask_path):
    """
    Load binary ground-truth mask.
    """

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        raise ValueError(f"Unable to read mask: {mask_path}")

    mask = cv2.resize(
        mask,
        IMAGE_SIZE,
        interpolation=cv2.INTER_NEAREST
    )

    mask = (mask > 127).astype(np.uint8)

    return mask


# ============================================================
# 7. METRIC CALCULATION
# ============================================================

def calculate_metrics(prediction, ground_truth):

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    intersection = np.logical_and(
        prediction,
        ground_truth
    ).sum()

    predicted_pixels = prediction.sum()
    actual_pixels = ground_truth.sum()

    dice = (
        (2 * intersection) /
        (predicted_pixels + actual_pixels + 1e-7)
    )

    iou = (
        intersection /
        (predicted_pixels + actual_pixels - intersection + 1e-7)
    )

    precision = (
        intersection /
        (predicted_pixels + 1e-7)
    )

    recall = (
        intersection /
        (actual_pixels + 1e-7)
    )

    actual_coverage = (
        actual_pixels / ground_truth.size
    ) * 100

    predicted_coverage = (
        predicted_pixels / prediction.size
    ) * 100

    return {
        "Dice": dice,
        "IoU": iou,
        "Precision": precision,
        "Recall": recall,
        "Actual_Coverage": actual_coverage,
        "Predicted_Coverage": predicted_coverage
    }


# ============================================================
# 8. PROCESS SELECTED TEST IMAGES
# ============================================================

results = []

print("\nStarting representative test image visualization...\n")

for index, filename in enumerate(selected_filenames, start=1):

    print("=" * 55)
    print(f"PROCESSING IMAGE {index}/{len(selected_filenames)}")
    print("=" * 55)

    print("Image:", filename)

    image_path = find_matching_file(IMAGE_DIR, filename)
    mask_path = find_matching_file(MASK_DIR, filename)

    original_image, image_tensor = load_image(image_path)
    ground_truth = load_mask(mask_path)

    image_tensor = image_tensor.to(device)

    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(image_tensor)

        if isinstance(output, (tuple, list)):
            output = output[0]

        if isinstance(output, dict):
            output = output.get("out", next(iter(output.values())))

        probability = torch.sigmoid(output)

        probability = probability.squeeze().cpu().numpy()

    # --------------------------------------------------------
    # BINARY PREDICTION
    # --------------------------------------------------------

    prediction = (
        probability >= THRESHOLD
    ).astype(np.uint8)

    metrics = calculate_metrics(
        prediction,
        ground_truth
    )

    print(f"Dice Score: {metrics['Dice']:.4f}")
    print(f"IoU Score: {metrics['IoU']:.4f}")
    print(f"Precision: {metrics['Precision']:.4f}")
    print(f"Recall: {metrics['Recall']:.4f}")
    print(
        f"Actual Coverage: "
        f"{metrics['Actual_Coverage']:.2f}%"
    )
    print(
        f"Predicted Coverage: "
        f"{metrics['Predicted_Coverage']:.2f}%"
    )

    # --------------------------------------------------------
    # RESIZE ORIGINAL IMAGE FOR VISUAL COMPARISON
    # --------------------------------------------------------

    display_image = cv2.resize(
        original_image,
        IMAGE_SIZE,
        interpolation=cv2.INTER_LINEAR
    )

    # --------------------------------------------------------
    # CREATE OVERLAY
    # --------------------------------------------------------

    overlay = display_image.copy()

    overlay[prediction == 1] = (
        0.5 * overlay[prediction == 1]
        + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    # --------------------------------------------------------
    # FIVE-PANEL VISUALIZATION
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1, 5,
        figsize=(22, 5)
    )

    axes[0].imshow(display_image)
    axes[0].set_title("Original Image")

    axes[1].imshow(
        ground_truth,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Ground Truth")

    axes[2].imshow(
        probability,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[2].set_title("Probability Map")

    axes[3].imshow(
        prediction,
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[3].set_title("Binary Prediction")

    axes[4].imshow(overlay)
    axes[4].set_title("Prediction Overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Image {index} | "
        f"Dice: {metrics['Dice']:.4f} | "
        f"IoU: {metrics['IoU']:.4f}",
        fontsize=13
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"representative_test_{index}.png"

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path)

    # --------------------------------------------------------
    # STORE METRICS
    # --------------------------------------------------------

    results.append({
        "Image": filename,
        **metrics
    })


# ============================================================
# 9. SAVE METRICS CSV
# ============================================================

results_df = pd.DataFrame(results)

csv_path = OUTPUT_DIR / "representative_test_image_metrics.csv"

results_df.to_csv(
    csv_path,
    index=False
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 65)
print("REPRESENTATIVE TEST IMAGE EVALUATION SUMMARY")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nAverage Dice:", round(results_df["Dice"].mean(), 4))
print("Average IoU:", round(results_df["IoU"].mean(), 4))

print(
    "Average Precision:",
    round(results_df["Precision"].mean(), 4)
)

print(
    "Average Recall:",
    round(results_df["Recall"].mean(), 4)
)

print(
    "Average Actual Coverage:",
    round(results_df["Actual_Coverage"].mean(), 2),
    "%"
)

print(
    "Average Predicted Coverage:",
    round(results_df["Predicted_Coverage"].mean(), 2),
    "%"
)

print("\nResults saved in:", OUTPUT_DIR)
print("Metrics CSV:", csv_path)

print("\nRepresentative test image visualization completed successfully.")

