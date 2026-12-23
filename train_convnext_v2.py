
import cv2
import csv
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from convnext_model import ConvNeXtSegmentation


# ---------------- CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parent

IMAGE_SIZE = (512, 384)  # width, height
BATCH_SIZE = 1
GRAD_ACCUMULATION = 4
EPOCHS = 50
LEARNING_RATE = 1e-4
EARLY_STOPPING_PATIENCE = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_PATH = ROOT / "models" / "best_convnext_model_v2.pth"
HISTORY_PATH = ROOT / "convnext_v2_training_history.csv"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------- DATASET ----------------

class PaddyDataset(Dataset):

    def __init__(self, split_file, augment=False):

        self.image_dir = ROOT / "RGB"
        self.mask_dir = ROOT / "Masks"
        self.augment = augment

        with open(ROOT / split_file, "r") as f:
            self.image_names = [
                line.strip() for line in f if line.strip()
            ]

        for name in self.image_names:
            mask_path = self.mask_dir / (Path(name).stem + ".png")

            if not (self.image_dir / name).exists():
                raise FileNotFoundError(self.image_dir / name)

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, index):

        name = self.image_names[index]

        image_path = self.image_dir / name
        mask_path = self.mask_dir / (Path(name).stem + ".png")

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise RuntimeError(f"Could not read {name}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = cv2.resize(
            image, IMAGE_SIZE, interpolation=cv2.INTER_AREA
        )

        mask = cv2.resize(
            mask, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST
        )

        mask = (mask > 127).astype(np.float32)

        # Mild geometric augmentation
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

        mask = torch.from_numpy(mask.copy()).unsqueeze(0).float()

        return image, mask


# ---------------- LOSS ----------------

def dice_loss(logits, targets):

    probabilities = torch.sigmoid(logits)

    smooth = 1e-6

    intersection = (probabilities * targets).sum(dim=(1, 2, 3))

    denominator = (
        probabilities.sum(dim=(1, 2, 3))
        + targets.sum(dim=(1, 2, 3))
    )

    dice = (2 * intersection + smooth) / (denominator + smooth)

    return 1 - dice.mean()


def combined_loss(logits, targets):

    bce = F.binary_cross_entropy_with_logits(logits, targets)

    dice = dice_loss(logits, targets)

    return 0.5 * bce + 0.5 * dice


# ---------------- VALIDATION ----------------

@torch.no_grad()
def validate(model, loader):

    model.eval()

    dice_scores = []

    for images, masks in tqdm(loader, desc="Validation", leave=False):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        with autocast(enabled=(DEVICE.type == "cuda")):
            logits = model(images)

        predictions = torch.sigmoid(logits) >= 0.5
        targets = masks >= 0.5

        intersection = (predictions & targets).sum().item()

        denominator = (
            predictions.sum().item() + targets.sum().item()
        )

        dice = (2 * intersection + 1e-6) / (denominator + 1e-6)

        dice_scores.append(dice)

    return float(np.mean(dice_scores))


# ---------------- MAIN TRAINING ----------------

def main():

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_dataset = PaddyDataset("train_list.txt", augment=True)
    val_dataset = PaddyDataset("val_list.txt", augment=False)

    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    model = ConvNeXtSegmentation(pretrained=False).to(DEVICE)

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3
    )

    scaler = GradScaler(enabled=(DEVICE.type == "cuda"))

    best_dice = 0.0
    patience_counter = 0

    history = []

    print("\nStarting ConvNeXt-Tiny training...")
    print("Old checkpoint will not be modified.")

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        optimizer.zero_grad(set_to_none=True)

        progress = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Epoch {epoch + 1}/{EPOCHS}"
        )

        for step, (images, masks) in progress:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            with autocast(enabled=(DEVICE.type == "cuda")):
                logits = model(images)
                loss = combined_loss(logits, masks)

                scaled_loss = loss / GRAD_ACCUMULATION

            scaler.scale(scaled_loss).backward()

            should_update = (
                (step + 1) % GRAD_ACCUMULATION == 0
                or (step + 1) == len(train_loader)
            )

            if should_update:

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item()

            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / len(train_loader)

        val_dice = validate(model, val_loader)

        scheduler.step(val_dice)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Training loss: {train_loss:.5f}")
        print(f"Validation Dice: {val_dice:.5f}")
        print(f"Learning rate: {current_lr:.7f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_dice": val_dice,
            "learning_rate": current_lr
        })

        with open(HISTORY_PATH, "w", newline="") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch", "train_loss",
                    "val_dice", "learning_rate"
                ]
            )

            writer.writeheader()
            writer.writerows(history)

        if val_dice > best_dice:

            best_dice = val_dice
            patience_counter = 0

            torch.save({
                "epoch": epoch + 1,
                "best_dice": best_dice,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "image_size": IMAGE_SIZE,
                "normalization_mean": MEAN.tolist(),
                "normalization_std": STD.tolist()
            }, CHECKPOINT_PATH)

            print("Best model saved:", CHECKPOINT_PATH)

        else:

            patience_counter += 1

        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")
            break

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    print("\nTRAINING COMPLETED")
    print("Best validation Dice:", best_dice)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Training history:", HISTORY_PATH)


if __name__ == "__main__":
    main()
