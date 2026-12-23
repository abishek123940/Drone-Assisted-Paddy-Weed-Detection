
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from convnext_model import ConvNeXtSegmentation

# Paths
BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "RGB"
MASK_DIR = BASE_DIR / "Masks"
MODEL_PATH = BASE_DIR / "models" / "best_convnext_model.pth"

IMAGE_PATH = "RGB/sample_image.JPG"
MASK_PATH = "Masks/sample_image.png"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Load model
model = ConvNeXtSegmentation(pretrained=False)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

print("Model loaded.")
print("Checkpoint epoch:", checkpoint.get("epoch"))
print("Checkpoint best Dice:", checkpoint.get("best_dice"))

# Load training image and matching mask
image_path = IMAGE_DIR / IMAGE_NAME
mask_path = MASK_DIR / (Path(IMAGE_NAME).stem + ".png")

if not image_path.exists():
    raise FileNotFoundError(image_path)

if not mask_path.exists():
    raise FileNotFoundError(mask_path)

image = cv2.imread(str(image_path))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
mask = (mask > 127).astype(np.uint8)

print("\nOriginal image shape:", image.shape)
print("Original mask shape:", mask.shape)
print("Mask values:", np.unique(mask))

# Same preprocessing as current validation script
image_resized = cv2.resize(
    image, (512, 384),
    interpolation=cv2.INTER_AREA
)

mask_resized = cv2.resize(
    mask, (512, 384),
    interpolation=cv2.INTER_NEAREST
)

image_array = image_resized.astype(np.float32) / 255.0

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

image_array = (image_array - mean) / std

image_tensor = torch.from_numpy(
    image_array
).permute(2, 0, 1).unsqueeze(0).to(device)
# Prediction
with torch.no_grad():
    logits = model(image_tensor)
    probabilities = torch.sigmoid(logits).squeeze().cpu().numpy()

print("\n========== TRAINING IMAGE DIAGNOSTICS ==========")
print("Logits min:", logits.min().item())
print("Logits max:", logits.max().item())
print("Logits mean:", logits.mean().item())

print("Probability min:", probabilities.min())
print("Probability max:", probabilities.max())
print("Probability mean:", probabilities.mean())

actual_coverage = np.mean(mask_resized) * 100

print("\nActual weed coverage:", round(actual_coverage, 2), "%")

# Compare multiple thresholds
print("\n========== THRESHOLD RESULTS ==========")

for threshold in [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]:

    prediction = (probabilities > threshold).astype(np.uint8)

    tp = np.sum((prediction == 1) & (mask_resized == 1))
    fp = np.sum((prediction == 1) & (mask_resized == 0))
    fn = np.sum((prediction == 0) & (mask_resized == 1))

    dice = (2 * tp) / (2 * tp + fp + fn + 1e-7)
    iou = tp / (tp + fp + fn + 1e-7)

    coverage = np.mean(prediction) * 100

    print(
        f"Threshold {threshold:.2f} | "
        f"Dice {dice:.4f} | "
        f"IoU {iou:.4f} | "
        f"Predicted coverage {coverage:.2f}%"
    )

# Save visualization at threshold 0.5
prediction = (probabilities > 0.5).astype(np.uint8)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image_resized)
plt.title("Training Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(mask_resized, cmap="gray", vmin=0, vmax=1)
plt.title("Ground Truth")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(prediction, cmap="gray", vmin=0, vmax=1)
plt.title("ConvNeXt Prediction (0.5)")
plt.axis("off")

plt.tight_layout()
plt.savefig(BASE_DIR / "training_image_test.png", dpi=200)
plt.show()

print("\nSaved: training_image_test.png")
