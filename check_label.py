
from pathlib import Path
import cv2

BASE_DIR = Path(__file__).resolve().parent

image_path = BASE_DIR / "dataset/dataset/images/test/101.jpg"
label_path = BASE_DIR / "dataset/dataset/labels/test/101.txt"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

height, width = image.shape[:2]

with open(label_path, "r") as f:
    lines = f.readlines()

for line in lines:
    values = line.strip().split()

    if len(values) != 5:
        continue

    class_id = int(values[0])
    x_center, y_center, box_width, box_height = map(float, values[1:])

    # Convert normalized YOLO coordinates to pixels
    x_center *= width
    y_center *= height
    box_width *= width
    box_height *= height

    x1 = int(x_center - box_width / 2)
    y1 = int(y_center - box_height / 2)
    x2 = int(x_center + box_width / 2)
    y2 = int(y_center + box_height / 2)

    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(
        image,
        f"Class {class_id}",
        (x1, max(25, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

output_dir = BASE_DIR / "output"
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "label_check_101.jpg"
cv2.imwrite(str(output_path), image)

print("Image dimensions:", width, "x", height)
print("Annotated image saved:", output_path)
