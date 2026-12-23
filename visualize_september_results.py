
import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from convnext_model import ConvNeXtSegmentation

# ==========================================
# PATHS AND SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

RGB_DIR = BASE_DIR / "RGB"
MASK_DIR = BASE_DIR / "Masks"

CHECKPOINT_PATH = BASE_DIR / "models" / "best_convnext_finetuned.pth"

RESULT_CSV = (
    BASE_DIR
    / "Regional_Performance_Analysis"
    / "test_images_with_region_and_gps.csv"
)

OUTPUT_DIR = BASE_DIR / "September_2024_Visual_Results"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_WIDTH = 512
IMAGE_HEIGHT = 384
THRESHOLD = 0.50

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ==========================================
# LOAD MODEL
# ==========================================

print("Using device:", DEVICE)
print("Loading fine-tuned ConvNeXt...")

model = ConvNeXtSegmentation().to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint loaded successfully.")
print("Epoch:", checkpoint["epoch"])
print("Best Dice:", checkpoint["best_dice"])

# ==========================================
# LOAD SEPTEMBER TEST IMAGES
# ==========================================

data = pd.read_csv(RESULT_CSV)

september = data[
    data["Acquisition_Period"].astype(str) == "2024-09"
].copy()

print("\nSeptember images found:", len(september))

# ==========================================
# IMAGE AND MASK HELPERS
# ==========================================

def find_file(folder, filename):

    path = folder / filename

    if path.exists():
        return path

    matches = list(folder.glob(Path(filename).stem + ".*"))

    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not find {filename} in {folder}"
    )


def load_image(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    original_height, original_width = image.shape[:2]

    resized = cv2.resize(
        image,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        interpolation=cv2.INTER_LINEAR
    )

    normalized = resized.astype(np.float32) / 255.0
    normalized = (normalized - MEAN) / STD

    tensor = torch.from_numpy(
        normalized.transpose(2, 0, 1)
    ).float().unsqueeze(0)

    return tensor, resized, (original_height, original_width)


def load_mask(mask_path):

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise ValueError(f"Cannot read mask: {mask_path}")

    mask = cv2.resize(
        mask,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        interpolation=cv2.INTER_NEAREST
    )

    return (mask > 127).astype(np.uint8)


# ==========================================
# PROCESS EACH SEPTEMBER IMAGE
# ==========================================

for index, row in september.reset_index(drop=True).iterrows():

    filename = row["Image"]

    print("\n" + "=" * 55)
    print(f"PROCESSING IMAGE {index + 1}/{len(september)}")
    print("Image:", filename)

    image_path = find_file(RGB_DIR, filename)
    mask_path = find_file(MASK_DIR, filename)

    input_tensor, original_image, original_size = load_image(image_path)

    ground_truth = load_mask(mask_path)

    input_tensor = input_tensor.to(DEVICE)

    # --------------------------------------
    # MODEL PREDICTION
    # --------------------------------------

    with torch.no_grad():

        logits = model(input_tensor)

        probability = torch.sigmoid(logits)

        probability = probability.squeeze().cpu().numpy()

    prediction = (probability >= THRESHOLD).astype(np.uint8)

    # --------------------------------------
    # METRICS
    # --------------------------------------

    intersection = np.logical_and(
        prediction == 1,
        ground_truth == 1
    ).sum()

    predicted_pixels = prediction.sum()
    actual_pixels = ground_truth.sum()

    dice = (
        2 * intersection / (predicted_pixels + actual_pixels)
        if predicted_pixels + actual_pixels > 0 else 1.0
    )

    union = np.logical_or(
        prediction == 1,
        ground_truth == 1
    ).sum()

    iou = intersection / union if union > 0 else 1.0

    print(f"Dice: {dice:.4f}")
    print(f"IoU: {iou:.4f}")

    # --------------------------------------
    # OVERLAY
    # --------------------------------------

    overlay = original_image.copy()

    overlay[prediction == 1] = (
        0.5 * overlay[prediction == 1]
        + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    # --------------------------------------
    # VISUALIZATION
    # --------------------------------------

    fig, axes = plt.subplots(1, 5, figsize=(22, 5))

    axes[0].imshow(original_image)
    axes[0].set_title("Original RGB")

    axes[1].imshow(ground_truth, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground Truth")

    axes[2].imshow(probability, cmap="viridis", vmin=0, vmax=1)
    axes[2].set_title("Probability Map")

    axes[3].imshow(prediction, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("Predicted Mask")

    axes[4].imshow(overlay)
    axes[4].set_title("Prediction Overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"September 2024 | Dice: {dice:.4f} | IoU: {iou:.4f}",
        fontsize=14
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"september_image_{index + 1}.png"

    plt.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path.name)


print("\n" + "=" * 55)
print("SEPTEMBER VISUALIZATION COMPLETED")
print("=" * 55)

print("Output folder:", OUTPUT_DIR)
