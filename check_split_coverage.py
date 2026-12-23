
import cv2
import numpy as np
from pathlib import Path

MASK_DIR = Path("Masks")

for split in ["train", "val", "test"]:
    with open(f"{split}_list.txt", "r") as f:
        filenames = [line.strip() for line in f if line.strip()]

    coverages = []

    for filename in filenames:
        mask_path = MASK_DIR / (Path(filename).stem + ".png")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if mask is not None:
            coverage = np.mean(mask > 127) * 100
            coverages.append(coverage)

    print(f"\n{split.upper()} SET")
    print("Images:", len(coverages))
    print(f"Average weed coverage: {np.mean(coverages):.2f}%")
    print(f"Minimum weed coverage: {np.min(coverages):.2f}%")
    print(f"Maximum weed coverage: {np.max(coverages):.2f}%")
