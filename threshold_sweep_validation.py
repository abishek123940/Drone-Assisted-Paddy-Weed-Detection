
import torch
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from convnext_model import ConvNeXtSegmentation

# Paths
BASE_DIR = Path(__file__).resolve().parent
RGB_DIR = BASE_DIR / "RGB"
MASK_DIR = BASE_DIR / "Masks"
VAL_LIST = BASE_DIR / "val_list.txt"
MODEL_PATH = BASE_DIR / "models" / "best_convnext_model.pth"

THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load model
checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model = ConvNeXtSegmentation(pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

# Read validation filenames
with open(VAL_LIST, "r") as f:
    filenames = [line.strip() for line in f if line.strip()]

print("Validation images:", len(filenames))

# Store totals for each threshold
totals = {
    t: {"TP": 0, "FP": 0, "FN": 0, "predicted_pixels": 0}
    for t in THRESHOLDS
}

total_actual_pixels = 0
total_pixels = 0

for filename in tqdm(filenames, desc="Threshold evaluation"):

    image_path = RGB_DIR / filename
    mask_path = MASK_DIR / (Path(filename).stem + ".png")

    if not image_path.exists() or not mask_path.exists():
        print("Missing file:", filename)
        continue

    image = cv2.imread(str(image_path))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    mask = (mask > 127).astype(np.uint8)

    image = cv2.resize(
        image, (512, 384),
        interpolation=cv2.INTER_AREA
    )

    mask = cv2.resize(
        mask, (512, 384),
        interpolation=cv2.INTER_NEAREST
    )

    image_tensor = torch.from_numpy(
        image.astype(np.float32) / 255.0
    ).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = torch.sigmoid(logits)[0, 0].cpu().numpy()

    actual = mask.astype(bool)

    total_actual_pixels += int(actual.sum())
    total_pixels += actual.size

    for threshold in THRESHOLDS:

        prediction = probabilities > threshold

        tp = int(np.sum(prediction & actual))
        fp = int(np.sum(prediction & ~actual))
        fn = int(np.sum(~prediction & actual))

        totals[threshold]["TP"] += tp
        totals[threshold]["FP"] += fp
        totals[threshold]["FN"] += fn
        totals[threshold]["predicted_pixels"] += int(prediction.sum())

print("\n========== VALIDATION THRESHOLD COMPARISON ==========")

print("Threshold | Dice | IoU | Precision | Recall | Predicted Coverage")

for threshold in THRESHOLDS:

    tp = totals[threshold]["TP"]
    fp = totals[threshold]["FP"]
    fn = totals[threshold]["FN"]

    dice = 2 * tp / (2 * tp + fp + fn + 1e-7)
    iou = tp / (tp + fp + fn + 1e-7)
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)

    coverage = (
        totals[threshold]["predicted_pixels"] /
        total_pixels * 100
    )

    print(
        f"{threshold:8.2f} | "
        f"{dice:.4f} | {iou:.4f} | "
        f"{precision:.4f} | {recall:.4f} | "
        f"{coverage:.2f}%"
    )

print("\nActual weed coverage:",
      round(total_actual_pixels / total_pixels * 100, 2), "%")
