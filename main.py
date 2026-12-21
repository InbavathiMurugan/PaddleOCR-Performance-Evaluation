"""CLI entry point for the PaddleOCR character recognition project."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ocr_engine import (
    CharacterOCR,
    OCRImageResult,
    ROIBox,
    generate_sample_image,
    load_roi_boxes,
    save_roi_boxes,
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff", ".tif"}
DEFAULT_INPUT_DIR = Path("input")
DEFAULT_ROI_JSON = Path("boxes.json")


def _collect_images(target: Path) -> list[Path]:
    """Return a sorted list of image paths from a single file or directory."""
    if target.is_file():
        return [target]
    if target.is_dir():
        images = [
            p for p in sorted(target.iterdir())
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        if not images:
            raise FileNotFoundError(f"No supported images found in directory: {target}")
        return images
    raise FileNotFoundError(f"Path does not exist: {target}")


def _print_result(result: OCRImageResult) -> None:
    """Print recognized text, character list, and confidence scores clearly."""
    print(f"\nImage: {result.image_path}")
    if result.roi_boxes:
        roi_desc = ", ".join(
            f"{r.get('label') or 'roi'}:{r.get('bbox')}" for r in result.roi_boxes
        )
        print(f"ROI boxes: {roi_desc}")
    print("-" * 60)
    if not result.lines:
        print("No characters or text detected.")
        return

    for idx, line in enumerate(result.lines, start=1):
        bbox_str = str(line.bbox) if line.bbox else "N/A"
        roi_tag = f"  roi: {line.roi_label}" if line.roi_label else ""
        print(
            f"[{idx}] Text: {line.text!r}  (confidence: {line.confidence:.2%})  "
            f"bbox: {bbox_str}{roi_tag}"
        )
        print(f"    Characters ({len(line.characters)}): {' '.join(line.characters)}")
        if line.words:
            word_boxes = ", ".join(
                f"{w['token']}:{w.get('bbox') or w.get('box', [])}" for w in line.words
            )
            print(f"    Word boxes: {word_boxes}")

    print("-" * 60)
    print(f"Total characters recognized: {len(result.characters)}")
    print(f"Combined text:\n{result.full_text}")
    if result.bbox_image_path:
        print(f"Bounding box image: {result.bbox_image_path}")
    if result.yolo_path:
        print(f"YOLO labels: {result.yolo_path}")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Simple character recognition CLI powered by PaddleOCR.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        help="Path to an input image or directory of images (default: input/ folder).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate a sample image and run character recognition on it.",
    )
    parser.add_argument(
        "--roi-json",
        type=Path,
        help="Path to a JSON file defining bounding boxes to detect within (default: boxes.json if present).",
    )
    parser.add_argument(
        "--no-roi",
        action="store_true",
        help="Ignore boxes.json and run detection on the full image.",
    )
    parser.add_argument(
        "--set-box",
        nargs=4,
        type=int,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Store a bounding box [X1, Y1, X2, Y2] into the ROI JSON file.",
    )
    parser.add_argument(
        "--append-box",
        action="store_true",
        help="Append --set-box to existing boxes instead of replacing them.",
    )
    parser.add_argument(
        "--box-label",
        default="",
        help="Optional label for the bounding box saved with --set-box.",
    )
    parser.add_argument(
        "--select-roi",
        action="store_true",
        help="Interactively draw bounding box(es) on the input image and save them to the ROI JSON file.",
    )
    parser.add_argument(
        "--lang",
        default="en",
        help="PaddleOCR language code (e.g., en, ch, fr, de, ta, hi). Default: en.",
    )
    parser.add_argument(
        "--rec-only",
        action="store_true",
        help="Run text recognition only (best for tightly cropped single-character/word images).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory to save annotated images and JSON files. Default: output.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save annotated images or JSON output files.",
    )
    parser.add_argument(
        "--box-level",
        choices=["line", "word", "both"],
        default="both",
        help="Bounding boxes to draw on the annotated output image. Default: both.",
    )
    parser.add_argument(
        "--no-box-labels",
        action="store_true",
        help="Draw bounding boxes without text/confidence label tags.",
    )
    parser.add_argument(
        "--yolo",
        action="store_true",
        help="Export normalized YOLO bounding box annotations (.txt) into the output directory.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full OCR results as JSON.",
    )
    return parser


def _select_roi_interactive(image_path: Path) -> list[ROIBox]:
    """Open an OpenCV window so the user can draw ROI bounding boxes with the mouse."""
    import cv2

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not open image for ROI selection: {image_path}")

    window_title = "Draw ROI boxes (SPACE/ENTER to add, ESC when done)"
    rects = cv2.selectROIs(window_title, img, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    selected: list[ROIBox] = []
    for idx, rect in enumerate(rects, start=1):
        x, y, w, h = (int(v) for v in rect)
        if w > 0 and h > 0:
            selected.append(ROIBox(bbox=[x, y, x + w, y + h], label=f"roi_{idx}"))
    return selected



def _resolve_images(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser
) -> list[Path]:
    """Resolve images from demo, explicit path, input folder or dataset."""

    # 1. Demo mode
    if args.demo:
        return [
            generate_sample_image(
                Path("samples") / "demo_chars.png"
            )
        ]

    # 2. User-provided image or directory
    if args.image is not None:
        return _collect_images(args.image)

    # 3. Check default input folder
    DEFAULT_INPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_images = [
        p for p in sorted(DEFAULT_INPUT_DIR.iterdir())
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if input_images:
        return input_images

    # 4. Fallback to existing dataset test images
    dataset_test_dir = Path("dataset") / "dataset" / "images" / "test"

    if dataset_test_dir.is_dir():
        try:
            return _collect_images(dataset_test_dir)
        except FileNotFoundError:
            pass

    # 5. No images available
    parser.error(
        "No images found. Add images to input/, "
        "provide --image <path>, or run --demo. "
        "The dataset test folder was also checked."
    )

    return []


def main(argv: list[str] | None = None) -> int:
    """Run the PaddleOCR character recognition CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    roi_target = args.roi_json or DEFAULT_ROI_JSON
    if args.set_box is not None:
        saved_path = save_roi_boxes(
            roi_target,
            [ROIBox(bbox=list(args.set_box), label=args.box_label)],
            append=args.append_box,
        )
        print(f"Saved bounding box {list(args.set_box)} to {saved_path}")
        if not args.demo and args.image is None:
            has_input_images = DEFAULT_INPUT_DIR.is_dir() and any(
                p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                for p in DEFAULT_INPUT_DIR.iterdir()
            )
            if not has_input_images:
                return 0

    image_paths = _resolve_images(args, parser)

    if args.select_roi:
        selected_rois = _select_roi_interactive(image_paths[0])
        if not selected_rois:
            print("No ROI bounding boxes selected; running without saving new ROIs.")
        else:
            saved_path = save_roi_boxes(roi_target, selected_rois, append=args.append_box)
            print(f"Saved {len(selected_rois)} ROI box(es) to {saved_path}")

    active_roi_json: Path | None = None
    if not args.no_roi:
        if args.roi_json is not None:
            active_roi_json = args.roi_json
        elif not args.demo and DEFAULT_ROI_JSON.is_file():
            active_roi_json = DEFAULT_ROI_JSON

    engine = CharacterOCR(lang=args.lang, rec_only=args.rec_only)
    save_dir = None if args.no_save else args.output_dir

    results: list[OCRImageResult] = []
    for img_path in image_paths:
        roi_boxes = load_roi_boxes(active_roi_json, image_path=img_path) if active_roi_json else None
        results.append(
            engine.recognize(
                img_path,
                output_dir=save_dir,
                box_level=args.box_level,
                show_box_labels=not args.no_box_labels,
                save_yolo=args.yolo,
                roi_boxes=roi_boxes or None,
            )
        )

    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2, ensure_ascii=False))
    else:
        for res in results:
            _print_result(res)
        if save_dir is not None:
            print(f"\nAnnotated output saved to: {save_dir.resolve()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
