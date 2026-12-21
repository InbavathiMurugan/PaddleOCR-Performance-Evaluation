
import cv2
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Input folders
IMAGE_DIR = BASE_DIR / "new_dataset_evaluation" / "images"
LABEL_DIR = BASE_DIR / "new_dataset_evaluation" / "labels"

# Output folder
OUTPUT_DIR = (
    BASE_DIR / "new_dataset_evaluation" / "cropped_plates"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

total_images = 0
total_crops = 0
failed_images = 0

# Supported image extensions
EXTENSIONS = [".jpg", ".jpeg", ".png"]

for label_path in LABEL_DIR.glob("*.txt"):

    image_path = None

    # Find matching image
    for extension in EXTENSIONS:

        candidate = IMAGE_DIR / (
            label_path.stem + extension
        )

        if candidate.exists():
            image_path = candidate
            break

    if image_path is None:
        failed_images += 1
        continue

    # Read image
    image = cv2.imread(str(image_path))

    if image is None:
        failed_images += 1
        continue

    height, width = image.shape[:2]

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    box_number = 0

    for line in lines:

        values = line.strip().split()

        if len(values) != 5:
            continue

        try:
            class_id = int(values[0])

            # Only number plate class
            if class_id != 0:
                continue

            x_center, y_center, box_width, box_height = (
                map(float, values[1:])
            )

        except ValueError:
            continue

        # Convert YOLO coordinates to pixels
        x1 = int(
            (x_center - box_width / 2) * width
        )

        y1 = int(
            (y_center - box_height / 2) * height
        )

        x2 = int(
            (x_center + box_width / 2) * width
        )

        y2 = int(
            (y_center + box_height / 2) * height
        )

        # Keep coordinates inside image
        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(width, x2)
        y2 = min(height, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        # Crop number plate
        plate_crop = image[y1:y2, x1:x2]

        box_number += 1
        total_crops += 1

        output_name = (
            f"{label_path.stem}_plate_{box_number}.jpg"
        )

        output_path = OUTPUT_DIR / output_name

        cv2.imwrite(
            str(output_path),
            plate_crop
        )

    total_images += 1

print("\n========== CROPPING SUMMARY ==========")
print("Processed images:", total_images)
print("Number plate crops:", total_crops)
print("Failed images:", failed_images)
print("Output folder:", OUTPUT_DIR)
print("======================================")
