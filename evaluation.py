
import pandas as pd
import re
from pathlib import Path

# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

base_dir = BASE_DIR / "new_dataset_evaluation"

prediction_file = base_dir / "ocr_predictions.csv"
ground_truth_file = base_dir / "ground_truth.csv"

# --------------------------------------------------
# 2. Check files
# --------------------------------------------------

if not prediction_file.exists():
    raise FileNotFoundError(prediction_file)

if not ground_truth_file.exists():
    raise FileNotFoundError(ground_truth_file)

# --------------------------------------------------
# 3. Load CSV files
# --------------------------------------------------

predictions = pd.read_csv(
    prediction_file,
    encoding="utf-8-sig"
)

ground_truth = pd.read_csv(
    ground_truth_file,
    encoding="utf-8-sig"
)

# Check required columns
required_prediction_columns = [
    "image",
    "predicted_text",
    "confidence",
    "inference_time_seconds"
]

required_ground_truth_columns = [
    "image",
    "ground_truth"
]

for column in required_prediction_columns:
    if column not in predictions.columns:
        raise ValueError(
            f"Missing prediction column: {column}"
        )

for column in required_ground_truth_columns:
    if column not in ground_truth.columns:
        raise ValueError(
            f"Missing ground truth column: {column}"
        )

# --------------------------------------------------
# 4. Merge CSV files
# --------------------------------------------------

data = pd.merge(
    predictions,
    ground_truth[
        ["image", "ground_truth"]
    ],
    on="image",
    how="inner"
)

# --------------------------------------------------
# 5. Normalize text
# --------------------------------------------------

def normalize_text(text):

    if pd.isna(text):
        return ""

    text = str(text).upper()

    # Ignore spaces and punctuation
    text = re.sub(
        r"[^A-Z0-9]",
        "",
        text
    )

    return text


data["predicted_normalized"] = (
    data["predicted_text"].apply(normalize_text)
)

data["ground_truth_normalized"] = (
    data["ground_truth"].apply(normalize_text)
)

# Exclude empty ground truth
data = data[
    data["ground_truth_normalized"] != ""
].copy()

# --------------------------------------------------
# 6. Exact Match Accuracy
# --------------------------------------------------

data["correct"] = (
    data["predicted_normalized"]
    == data["ground_truth_normalized"]
)

total = len(data)

correct = int(data["correct"].sum())

incorrect = total - correct

accuracy = (
    correct / total * 100
    if total else 0
)

# --------------------------------------------------
# 7. Levenshtein Distance
# --------------------------------------------------

def edit_distance(reference, prediction):

    rows = len(reference) + 1
    cols = len(prediction) + 1

    dp = [
        [0] * cols
        for _ in range(rows)
    ]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):

        for j in range(1, cols):

            cost = (
                0
                if reference[i - 1] == prediction[j - 1]
                else 1
            )

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    return dp[-1][-1]


# --------------------------------------------------
# 8. Character Error Rate (CER)
# --------------------------------------------------

total_character_errors = 0
total_characters = 0

for _, row in data.iterrows():

    gt = row["ground_truth_normalized"]

    pred = row["predicted_normalized"]

    total_character_errors += edit_distance(
        gt,
        pred
    )

    total_characters += len(gt)

cer = (
    total_character_errors / total_characters * 100
    if total_characters else 0
)

# --------------------------------------------------
# 9. Word Error Rate (WER)
# --------------------------------------------------

total_word_errors = 0
total_words = 0

for _, row in data.iterrows():

    gt = str(row["ground_truth"]).upper().split()

    pred = str(row["predicted_text"]).upper().split()

    total_word_errors += edit_distance(
        gt,
        pred
    )

    total_words += len(gt)

wer = (
    total_word_errors / total_words * 100
    if total_words else 0
)

# --------------------------------------------------
# 10. Confidence and inference time
# --------------------------------------------------

data["confidence"] = pd.to_numeric(
    data["confidence"],
    errors="coerce"
)

data["inference_time_seconds"] = pd.to_numeric(
    data["inference_time_seconds"],
    errors="coerce"
)

average_confidence = data["confidence"].mean()

average_inference_time = (
    data["inference_time_seconds"].mean()
)

# --------------------------------------------------
# 11. Display results
# --------------------------------------------------

print("\n========== OCR EVALUATION RESULTS ==========")

print(f"Total evaluated samples : {total}")

print(f"Correct predictions     : {correct}")

print(f"Incorrect predictions   : {incorrect}")

print(f"\nExact Match Accuracy    : {accuracy:.2f}%")

print(f"Character Error Rate    : {cer:.2f}%")

print(f"Word Error Rate         : {wer:.2f}%")

print(
    f"\nAverage OCR Confidence  : "
    f"{average_confidence:.4f}"
    if pd.notna(average_confidence)
    else "\nAverage OCR Confidence  : N/A"
)

print(
    f"Average Inference Time  : "
    f"{average_inference_time:.4f} seconds"
    if pd.notna(average_inference_time)
    else "Average Inference Time  : N/A"
)

print("\n============================================")

# --------------------------------------------------
# 12. Save incorrect predictions
# --------------------------------------------------

incorrect_rows = data[
    ~data["correct"]
]

output_file = (
    base_dir / "evaluation_mismatches.csv"
)

incorrect_rows.to_csv(
    output_file,
    index=False
)

print("\nIncorrect predictions saved to:")
print(output_file)
