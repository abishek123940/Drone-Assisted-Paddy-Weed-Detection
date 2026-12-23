
import cv2
from pathlib import Path

RGB_DIR = Path("RGB")
MASK_DIR = Path("Masks")

image_files = sorted(RGB_DIR.glob("*.JPG"))

print("Total RGB images:", len(image_files))
print("\nFirst 5 image dimensions:")

for image_path in image_files[:5]:

    mask_path = MASK_DIR / (image_path.stem + ".png")

    image = cv2.imread(str(image_path))
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    print("\nImage:", image_path.name)
    print("Image dimensions:", image.shape)
    print("Mask dimensions:", mask.shape)
