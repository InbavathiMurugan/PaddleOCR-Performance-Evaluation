# PaddleOCR-Based Number Plate Recognition System

## 1. Project Overview

This project focuses on automatic vehicle number plate recognition using computer vision and Optical Character Recognition (OCR).

The system detects number plates from vehicle images, extracts the plate regions and recognizes the characters using PaddleOCR.

It also includes an OCR evaluation pipeline to measure recognition performance using manually verified ground-truth data.

### Key Technologies

- Python 3.12
- OpenCV
- PaddleOCR
- PaddlePaddle
- YOLO Object Detection
- NumPy
- Pandas
- Levenshtein Distance

## 2. Project Objectives

- Detect vehicle number plates from images.
- Extract number plate regions using YOLO annotations.
- Perform character recognition using PaddleOCR.
- Generate OCR prediction CSV files.
- Prepare ground-truth data for evaluation.
- Evaluate OCR recognition performance.
- Identify incorrect predictions for further analysis.

## 3. Project Architecture

```text
Input Vehicle Images
        |
        v
Number Plate Detection
        |
        v
Number Plate Cropping
        |
        v
Image Preprocessing
        |
        v
PaddleOCR Recognition
        |
        v
Recognized Number Plate Text
        |
        v
OCR Predictions CSV
        |
        v
Ground Truth Comparison
        |
        v
Performance Evaluation
        |
        v
Accuracy, CER, WER
```

## 4. Project Structure

```text
paddleocr-project/
│
├── new_dataset_evaluation/
│   ├── images/
│   ├── labels/
│   ├── cropped_plates/
│   ├── ocr_predictions.csv
│   ├── ground_truth.csv
│   └── evaluation_mismatches.csv
│
├── output/
│
├── preprocessing/
│   ├── create_ground_truth_file.py
│   └── crop_number_plates.py
│
├── boxes.json
├── check_label.py
├── dataset.zip
├── evaluation.py
├── main.py
├── ocr_engine.py
├── train.py
├── test_bbox.py
├── test_ocr.py
│
├── README.md
└── requirements.txt
```

## 5. Environment Setup

### Prerequisites

- Python 3.12
- Visual Studio Code
- Windows operating system
- Python virtual environment

### Step 1: Create virtual environment

```bash
python -m venv .venv312
```

### Step 2: Activate virtual environment

PowerShell:

```powershell
.\.venv312\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

Alternatively, install the main libraries:

```bash
pip install pandas opencv-python numpy paddleocr
```

Install the compatible PaddlePaddle package according to the official PaddleOCR installation instructions.

## 6. Dataset Preparation

The evaluation dataset contains:

- Vehicle images.
- YOLO annotation files.
- Cropped number plate images.
- OCR prediction records.
- Manually verified ground-truth records.

### Dataset directory

```text
new_dataset_evaluation/
│
├── images/
├── labels/
├── cropped_plates/
│
├── ocr_predictions.csv
├── ground_truth.csv
└── evaluation_mismatches.csv
```

### YOLO Annotation Format

The number plate detection annotations use the YOLO format:

```text
class_id x_center y_center width height
```

The coordinates are normalized relative to the original image dimensions.

Class ID `0` represents the number plate in the cropping script.

## 7. Execution Workflow

### Step 1: Crop Number Plates

Execute:

```bash
python preprocessing/crop_number_plates.py
```

This script:

- Reads images and YOLO labels.
- Identifies number plate bounding boxes.
- Converts normalized coordinates into pixel coordinates.
- Crops number plate regions.
- Saves cropped images in `cropped_plates/`.

### Step 2: OCR Prediction

Run the OCR prediction pipeline through the project's configured entry point.

```bash
python main.py
```

The OCR prediction process generates:

```text
new_dataset_evaluation/ocr_predictions.csv
```

The CSV contains prediction information such as:

- Image filename.
- Predicted text.
- OCR confidence.
- Inference time.

### Step 3: Ground Truth Preparation

Execute:

```bash
python preprocessing/create_ground_truth_file.py
```

This prepares the ground-truth CSV using the prediction records.

Manually enter the actual number plate text in the `ground_truth` column.

Ground-truth annotations must be verified against the original plate images.

**Note:** Running the preparation script again overwrites existing annotations.

### Step 4: OCR Evaluation

Execute:

```bash
python evaluation.py
```

The evaluation script compares OCR predictions with manually verified ground truth.

It calculates:

- Exact Match Accuracy
- Character Error Rate (CER)
- Word Error Rate (WER)
- Average OCR Confidence
- Average Inference Time

Incorrect predictions are saved in:

```text
new_dataset_evaluation/evaluation_mismatches.csv
```

## 8. Evaluation Metrics

### Exact Match Accuracy

Measures the percentage of number plates recognized completely correctly.

### Character Error Rate (CER)

Measures character-level recognition errors using Levenshtein distance.

### Word Error Rate (WER)

Measures word-level recognition errors.

For number plate recognition, CER and exact-match accuracy are particularly useful.

### OCR Confidence

Measures the average confidence score returned by the OCR engine.

### Inference Time

Measures the average recorded OCR processing time per image.

## 9. Current Evaluation Results

The following results were obtained from the current manually annotated evaluation dataset.

| Metric | Result |
|---|---:|
| Total Evaluated Samples | 246 |
| Correct Predictions | 227 |
| Incorrect Predictions | 19 |
| Exact Match Accuracy | 92.28% |
| Character Error Rate | 5.70% |
| Word Error Rate | 6.35% |
| Average OCR Confidence | 0.9720 |
| Average Inference Time | 0.7280 seconds |

### Performance Summary

The current evaluation achieved an exact-match recognition accuracy of **92.28%** on 246 manually annotated samples.

The results provide a baseline for further improvements in number plate detection, image preprocessing and OCR character recognition.

## 10. Output Files

| File | Description |
|---|---|
| `ocr_predictions.csv` | OCR prediction records |
| `ground_truth.csv` | Manually verified plate text |
| `evaluation_mismatches.csv` | Incorrect OCR predictions |
| `cropped_plates/` | Extracted number plate images |

## 11. Future Improvements

- Improve recognition of blurred and damaged number plates.
- Experiment with different image preprocessing techniques.
- Analyze character-level recognition errors.
- Improve detection and cropping accuracy.
- Optimize OCR inference time.
- Evaluate performance under different lighting conditions.
- Develop a visual interface for ground-truth annotation.

## 12. Author

**Project:** PaddleOCR-Based Number Plate Recognition System

**Domain:** Artificial Intelligence, Computer Vision and OCR

**Primary Framework:** PaddleOCR

---

*This project is developed for vehicle number plate detection, character recognition and OCR performance evaluation.*