
import pandas as pd
import torch
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from convnext_model import ConvNeXtSegmentation

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "RGB"
MASK_DIR = BASE_DIR / "Masks"

# Tversky checkpoint
MODEL_PATH = BASE_DIR / "models" / "best_convnext_tversky.pth"

VAL_LIST = BASE_DIR / "val_list.txt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load model
model = ConvNeXtSegmentation(pretrained=False)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

print("Tversky checkpoint loaded successfully.")
print("Checkpoint epoch:", checkpoint["epoch"])
print("Checkpoint best Dice:", checkpoint["best_dice"])
print("Loss function:", checkpoint.get("loss_function", "Tversky"))
print("Alpha:", checkpoint.get("alpha", 0.3))
print("Beta:", checkpoint.get("beta", 0.7))

# ImageNet normalization
mean = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

std = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

# Load validation filenames
with open(VAL_LIST, "r") as f:
    filenames = [line.strip() for line in f if line.strip()]

print("Validation images:", len(filenames))

thresholds = [0.20, 0.30, 0.40, 0.50]

results = {
    t: {"tp": 0, "fp": 0, "fn": 0, "dice": [], "iou": []}
    for t in thresholds
}

# Evaluate model
with torch.inference_mode():

    for filename in tqdm(filenames, desc="Evaluating Tversky"):

        image_path = IMAGE_DIR / filename
        mask_path = MASK_DIR / (Path(filename).stem + ".png")

        image = cv2.imread(str(image_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise FileNotFoundError(
                f"Missing image or mask: {filename}"
            )

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = cv2.resize(
            image,
            (512, 384),
            interpolation=cv2.INTER_AREA
        )

        mask = cv2.resize(
            mask,
            (512, 384),
            interpolation=cv2.INTER_NEAREST
        )

        actual = (mask > 127).astype(np.uint8)

        image_array = image.astype(np.float32) / 255.0
        image_array = (image_array - mean) / std

        image_tensor = torch.from_numpy(
            image_array
        ).permute(2, 0, 1).unsqueeze(0).to(device)

        logits = model(image_tensor)
        probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

        for t in thresholds:

            prediction = (probability > t).astype(np.uint8)

            tp = np.sum((prediction == 1) & (actual == 1))
            fp = np.sum((prediction == 1) & (actual == 0))
            fn = np.sum((prediction == 0) & (actual == 1))

            dice = (2 * tp) / (2 * tp + fp + fn + 1e-7)
            iou = tp / (tp + fp + fn + 1e-7)

            results[t]["tp"] += int(tp)
            results[t]["fp"] += int(fp)
            results[t]["fn"] += int(fn)

            results[t]["dice"].append(dice)
            results[t]["iou"].append(iou)

# Print results
print("\n========== TVERSKY VALIDATION RESULTS ==========")

for t in thresholds:

    r = results[t]

    tp = r["tp"]
    fp = r["fp"]
    fn = r["fn"]

    overall_dice = (2 * tp) / (2 * tp + fp + fn + 1e-7)
    overall_iou = tp / (tp + fp + fn + 1e-7)

    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)

    print(f"\nTHRESHOLD: {t:.2f}")
    print(f"Overall Dice: {overall_dice:.4f}")
    print(f"Overall IoU: {overall_iou:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"Mean Image Dice: {np.mean(r['dice']):.4f}")
    print(f"Mean Image IoU: {np.mean(r['iou']):.4f}")

# Save separate Tversky results
summary = []

for t in thresholds:

    r = results[t]
    tp, fp, fn = r["tp"], r["fp"], r["fn"]

    summary.append({
        "Threshold": t,
        "Overall_Dice": (2 * tp) / (2 * tp + fp + fn + 1e-7),
        "Overall_IoU": tp / (tp + fp + fn + 1e-7),
        "Precision": tp / (tp + fp + 1e-7),
        "Recall": tp / (tp + fn + 1e-7),
        "Mean_Image_Dice": np.mean(r["dice"]),
        "Mean_Image_IoU": np.mean(r["iou"])
    })

output_path = BASE_DIR / "tversky_validation_summary.csv"

pd.DataFrame(summary).to_csv(
    output_path,
    index=False
)

print("\nTversky validation evaluation completed.")
print("Saved:", output_path)
