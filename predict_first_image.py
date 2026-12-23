import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt

from convnext_model import ConvNeXtSegmentation

# Paths
IMAGE_PATH = "RGB/sample_image.JPG"
MASK_PATH = "Masks/sample_image.png"

MODEL_PATH = "models/best_convnext_model.pth"

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

model = ConvNeXtSegmentation(pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

# Read RGB image
image = cv2.imread(IMAGE_PATH)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Read ground-truth mask
mask = cv2.imread(MASK_PATH, cv2.IMREAD_GRAYSCALE)
mask = (mask > 127).astype(np.uint8)

# Resize image and mask
input_image = cv2.resize(
    image, (512, 384), interpolation=cv2.INTER_AREA
)

target_mask = cv2.resize(
    mask, (512, 384), interpolation=cv2.INTER_NEAREST
)

# Convert image to tensor
input_tensor = torch.from_numpy(
    input_image.astype(np.float32) / 255.0
).permute(2, 0, 1).unsqueeze(0).to(device)

# Prediction
with torch.no_grad():
    output = model(input_tensor)
    probability = torch.sigmoid(output)
    print("Minimum probability:", probability.min().item())
    print("Maximum probability:", probability.max().item())
    print("Mean probability:", probability.mean().item())
    print("Pixels above 0.1:", (probability > 0.1).sum().item())
    print("Pixels above 0.3:", (probability > 0.3).sum().item())
    print("Pixels above 0.5:", (probability > 0.5).sum().item())
    prediction = (probability > 0.5).cpu().numpy()[0, 0]

# Calculate metrics
prediction = prediction.astype(np.uint8)

tp = np.sum((prediction == 1) & (target_mask == 1))
fp = np.sum((prediction == 1) & (target_mask == 0))
fn = np.sum((prediction == 0) & (target_mask == 1))

dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
iou = tp / (tp + fp + fn + 1e-8)
precision = tp / (tp + fp + 1e-8)
recall = tp / (tp + fn + 1e-8)

print("FIRST IMAGE SEGMENTATION RESULTS")
print("=" * 40)
print("Dice:", round(dice, 4))
print("IoU:", round(iou, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("Actual weed coverage:", round(target_mask.mean() * 100, 2), "%")
print("Predicted weed coverage:", round(prediction.mean() * 100, 2), "%")

# Visualize results
predicted_full = cv2.resize(
    prediction, (image.shape[1], image.shape[0]),
    interpolation=cv2.INTER_NEAREST
)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Paddy Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(mask, cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(image)
plt.imshow(predicted_full, cmap="Reds", alpha=0.45)
plt.title("ConvNeXt Prediction")
plt.axis("off")

plt.tight_layout()
plt.savefig("first_prediction.png", dpi=150)
plt.show()

print("\nSaved visualization: first_prediction.png")