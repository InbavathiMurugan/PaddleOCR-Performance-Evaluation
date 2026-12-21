
import csv
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# File paths
PREDICTION_FILE = (
    BASE_DIR / "new_dataset_evaluation" / "ocr_predictions.csv"
)

GROUND_TRUTH_FILE = (
    BASE_DIR / "new_dataset_evaluation" / "ground_truth.csv"
)

# Check prediction file
if not PREDICTION_FILE.exists():
    raise FileNotFoundError(
        f"Prediction file not found: {PREDICTION_FILE}"
    )

# Read predictions
with open(PREDICTION_FILE, "r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)
    predictions = list(reader)

# Select first 250 images
selected = predictions[:250]

# Create ground truth CSV
with open(
    GROUND_TRUTH_FILE,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "image",
        "predicted_text",
        "ground_truth"
    ])

    for item in selected:
        writer.writerow([
            item["image"],
            item["predicted_text"],
            ""
        ])

print("\n========== GROUND TRUTH ==========")
print("Selected images:", len(selected))
print("Output file:", GROUND_TRUTH_FILE)
print("==================================")
