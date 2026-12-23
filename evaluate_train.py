
import torch
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
from convnext_model import ConvNeXtSegmentation

BASE_DIR = Path(__file__).resolve().parent

RGB_DIR = BASE_DIR / "RGB"
MASK_DIR = BASE_DIR / "Masks"
TRAIN_LIST = BASE_DIR / "train_list.txt"
MODEL_PATH = BASE_DIR / "models" / "best_convnext_model.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model = ConvNeXtSegmentation(pretrained=False)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

with open(TRAIN_LIST, "r") as f:
    filenames = [line.strip() for line in f if line.strip()]

TP = FP = FN = 0
total_actual = 0
total_predicted = 0
total_pixels = 0

for filename in tqdm(filenames, desc="Training evaluation"):

    image_path = RGB_DIR / filename
    mask_path = MASK_DIR / (Path(filename).stem + ".png")

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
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

    prediction = probabilities > 0.5
    actual = mask.astype(bool)

    TP += int(np.sum(prediction & actual))
    FP += int(np.sum(prediction & ~actual))
    FN += int(np.sum(~prediction & actual))

    total_actual += int(actual.sum())
    total_predicted += int(prediction.sum())
    total_pixels += actual.size

dice = 2 * TP / (2 * TP + FP + FN + 1e-7)
iou = TP / (TP + FP + FN + 1e-7)
precision = TP / (TP + FP + 1e-7)
recall = TP / (TP + FN + 1e-7)

print("\n========== TRAINING DATA RESULTS ==========")
print("Images:", len(filenames))
print("Dice:", round(dice, 4))
print("IoU:", round(iou, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("Actual coverage:", round(total_actual / total_pixels * 100, 2), "%")
print("Predicted coverage:", round(total_predicted / total_pixels * 100, 2), "%")
