
import cv2
import csv
import torch
import numpy as np

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from convnext_model import ConvNeXtSegmentation


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OLD_CHECKPOINT = ROOT / "models" / "best_convnext_model.pth"

NEW_CHECKPOINT = ROOT / "models" / "best_convnext_tversky.pth"

HISTORY_FILE = ROOT / "tversky_history.csv"

IMAGE_SIZE = (512, 384)
BATCH_SIZE = 1
EPOCHS = 15
LEARNING_RATE = 1e-5
PATIENCE = 5

# Tversky parameters
ALPHA = 0.3
BETA = 0.7

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ==========================================
# DATASET
# ==========================================

class PaddyDataset(Dataset):

    def __init__(self, split_file, augment=False):

        self.image_dir = ROOT / "RGB"
        self.mask_dir = ROOT / "Masks"
        self.augment = augment

        with open(ROOT / split_file) as f:
            self.names = [x.strip() for x in f if x.strip()]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):

        name = self.names[index]

        image = cv2.imread(str(self.image_dir / name))

        mask_path = self.mask_dir / (Path(name).stem + ".png")

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None or mask is None:
            raise RuntimeError(f"Cannot read image or mask: {name}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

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

        mask = (mask > 127).astype(np.float32)

        if self.augment:

            if np.random.random() < 0.5:
                image = np.fliplr(image).copy()
                mask = np.fliplr(mask).copy()

            if np.random.random() < 0.5:
                image = np.flipud(image).copy()
                mask = np.flipud(mask).copy()

        image = image.astype(np.float32) / 255.0
        image = (image - MEAN) / STD

        image = torch.from_numpy(
            image.transpose(2, 0, 1).copy()
        ).float()

        mask = torch.from_numpy(
            mask.copy()
        ).unsqueeze(0).float()

        return image, mask


# ==========================================
# TVERSKY LOSS
# ==========================================

def tversky_loss(logits, targets):

    probabilities = torch.sigmoid(logits)

    probabilities = probabilities.reshape(
        probabilities.shape[0], -1
    )

    targets = targets.reshape(
        targets.shape[0], -1
    )

    true_positive = (probabilities * targets).sum(dim=1)

    false_positive = (
        probabilities * (1 - targets)
    ).sum(dim=1)

    false_negative = (
        (1 - probabilities) * targets
    ).sum(dim=1)

    tversky_index = (
        true_positive + 1e-6
    ) / (
        true_positive
        + ALPHA * false_positive
        + BETA * false_negative
        + 1e-6
    )

    return 1 - tversky_index.mean()


# ==========================================
# VALIDATION
# ==========================================

@torch.no_grad()
def validate(model, loader):

    model.eval()

    intersection_total = 0
    denominator_total = 0

    for images, masks in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        with autocast(enabled=(DEVICE.type == "cuda")):
            logits = model(images)

        predictions = torch.sigmoid(logits) >= 0.5
        targets = masks >= 0.5

        intersection_total += (
            predictions & targets
        ).sum().item()

        denominator_total += (
            predictions.sum().item()
            + targets.sum().item()
        )

    dice = (
        2 * intersection_total + 1e-6
    ) / (
        denominator_total + 1e-6
    )

    return float(dice)


# ==========================================
# TRAINING
# ==========================================

def main():

    print("Using device:", DEVICE)
    print("Loss function: Tversky Loss")
    print("Alpha:", ALPHA)
    print("Beta:", BETA)

    checkpoint = torch.load(
        OLD_CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model = ConvNeXtSegmentation(
        pretrained=False
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    print("\nOriginal ConvNeXt checkpoint loaded.")
    print("Original epoch:", checkpoint["epoch"])
    print("Original best Dice:", checkpoint["best_dice"])

    # Freeze feature extractor
    for parameter in model.backbone.parameters():
        parameter.requires_grad = False

    train_dataset = PaddyDataset(
        "train_list.txt",
        augment=True
    )

    val_dataset = PaddyDataset(
        "val_list.txt",
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    optimizer = AdamW(
        model.decoder.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5
    )

    scaler = GradScaler(
        enabled=(DEVICE.type == "cuda")
    )

    best_dice = -1.0
    patience_count = 0
    history = []

    # ======================================
    # EPOCH LOOP
    # ======================================

    for epoch in range(EPOCHS):

        model.train()
        model.backbone.eval()

        total_loss = 0.0

        for images, masks in tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        ):

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            with autocast(
                enabled=(DEVICE.type == "cuda")
            ):

                logits = model(images)

                loss = tversky_loss(
                    logits,
                    masks
                )

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        val_dice = validate(
            model,
            val_loader
        )

        print(f"\nEpoch: {epoch + 1}")
        print(f"Training Tversky loss: {train_loss:.5f}")
        print(f"Validation Dice: {val_dice:.5f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_dice": val_dice
        })

        with open(
            HISTORY_FILE,
            "w",
            newline=""
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "val_dice"
                ]
            )

            writer.writeheader()
            writer.writerows(history)

        if val_dice > best_dice:

            best_dice = val_dice
            patience_count = 0

            torch.save({

                "epoch": epoch + 1,
                "best_dice": best_dice,
                "model_state_dict": model.state_dict(),

                "normalization_mean": MEAN.tolist(),
                "normalization_std": STD.tolist(),

                "image_size": IMAGE_SIZE,

                "loss_function": "Tversky",
                "alpha": ALPHA,
                "beta": BETA

            }, NEW_CHECKPOINT)

            print("Best Tversky checkpoint saved.")

        else:

            patience_count += 1

        if patience_count >= PATIENCE:

            print("\nEarly stopping.")
            break

    print("\nTversky fine-tuning completed.")

    print("Best validation Dice:", best_dice)

    print("Checkpoint:", NEW_CHECKPOINT)

    print("History:", HISTORY_FILE)


if __name__ == "__main__":
    main()
