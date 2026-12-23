import os
import cv2
import numpy as np

RGB_DIR = "RGB"
MASK_DIR = "Masks"

rgb_files = sorted(os.listdir(RGB_DIR))
mask_files = sorted(os.listdir(MASK_DIR))

print("RGB images:", len(rgb_files))
print("Masks:", len(mask_files))

# Check matching filenames
matched = 0

for image_name in rgb_files:
    mask_name = os.path.splitext(image_name)[0] + ".png"

    if mask_name in mask_files:
        matched += 1

print("Matched image-mask pairs:", matched)
print("Missing masks:", len(rgb_files) - matched)

# Inspect first image and mask
image_name = rgb_files[0]
mask_name = os.path.splitext(image_name)[0] + ".png"

image = cv2.imread(os.path.join(RGB_DIR, image_name))
mask = cv2.imread(
    os.path.join(MASK_DIR, mask_name),
    cv2.IMREAD_GRAYSCALE
)

print("\nIMAGE DETAILS")
print("Image shape:", image.shape)

print("\nMASK DETAILS")
print("Mask shape:", mask.shape)
print("Mask pixel values:", np.unique(mask))