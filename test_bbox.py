"""Unit tests for bounding box extraction, drawing, YOLO export, and CLI options."""

from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageChops

import main
from ocr_engine import (
    CharacterOCR,
    OCRImageResult,
    ROIBox,
    RecognizedLine,
    _poly_to_bbox,
    _to_int_box,
    draw_bounding_boxes,
    export_yolo_bboxes,
    load_roi_boxes,
    save_roi_boxes,
)


class FakePredictItem:
    """Minimal PaddleOCR result item stub for testing CharacterOCR.recognize."""

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def get(self, key: str, default=None):
        return self._payload.get(key, default)

    def save_to_img(self, out_dir: str) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)

    def save_to_json(self, out_dir: str) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)


class BoundingBoxTests(unittest.TestCase):
    """Tests covering bounding box conversion, visualization, export, and CLI."""

    def test_box_conversions(self) -> None:
        poly = _to_int_box([[10.2, 20.6], [110.4, 20.1], [110.1, 60.8], [10.4, 60.2]])
        self.assertEqual(poly, [[10, 21], [110, 20], [110, 61], [10, 60]])
        self.assertEqual(_poly_to_bbox(poly), [10, 20, 110, 61])

        rect_poly = _to_int_box([5, 8, 55, 28])
        self.assertEqual(rect_poly, [[5, 8], [55, 8], [55, 28], [5, 28]])
        self.assertEqual(_poly_to_bbox(rect_poly), [5, 8, 55, 28])
        self.assertEqual(_poly_to_bbox([]), [])

    def test_draw_bounding_boxes_modifies_image_for_all_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_img = tmp_dir / "sample.png"
            Image.new("RGB", (400, 200), color="white").save(src_img)

            result = OCRImageResult(
                image_path=str(src_img),
                full_text="HELLO WORLD",
                characters=list("HELLOWORLD"),
                lines=[
                    RecognizedLine(
                        text="HELLO WORLD",
                        confidence=0.985,
                        box=[[20, 40], [320, 40], [320, 90], [20, 90]],
                        bbox=[20, 40, 320, 90],
                        characters=list("HELLOWORLD"),
                        words=[
                            {
                                "token": "HELLO",
                                "box": [[20, 42], [150, 42], [150, 88], [20, 88]],
                                "bbox": [20, 42, 150, 88],
                            },
                            {
                                "token": "WORLD",
                                "box": [[170, 42], [320, 42], [320, 88], [170, 88]],
                                "bbox": [170, 42, 320, 88],
                            },
                        ],
                    )
                ],
            )

            with Image.open(src_img) as orig:
                for mode in ("line", "word", "both"):
                    out_img = tmp_dir / f"out_{mode}.png"
                    saved = draw_bounding_boxes(src_img, result, out_img, box_level=mode)
                    self.assertTrue(saved.is_file())
                    with Image.open(saved) as annotated:
                        diff = ImageChops.difference(orig, annotated)
                        self.assertIsNotNone(diff.getbbox(), f"Expected drawn pixels for mode={mode}")

            with self.assertRaises(ValueError):
                draw_bounding_boxes(src_img, result, tmp_dir / "bad.png", box_level="invalid")

    def test_export_yolo_bboxes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_img = tmp_dir / "sample.png"
            Image.new("RGB", (200, 100), color="white").save(src_img)

            result = OCRImageResult(
                image_path=str(src_img),
                full_text="AB",
                characters=["A", "B"],
                lines=[
                    RecognizedLine(
                        text="AB",
                        confidence=0.99,
                        box=[[20, 10], [120, 10], [120, 50], [20, 50]],
                        bbox=[20, 10, 120, 50],
                        characters=["A", "B"],
                        words=[
                            {"token": "A", "box": [], "bbox": [20, 10, 60, 50]},
                            {"token": "B", "box": [], "bbox": [80, 10, 120, 50]},
                        ],
                    )
                ],
            )

            line_txt = export_yolo_bboxes(src_img, result, tmp_dir / "line.txt", box_level="line")
            self.assertEqual(line_txt.read_text(encoding="utf-8").strip(), "0 0.350000 0.300000 0.500000 0.400000")

            word_txt = export_yolo_bboxes(src_img, result, tmp_dir / "word.txt", box_level="word")
            lines = word_txt.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0], "0 0.200000 0.300000 0.200000 0.400000")
            self.assertEqual(lines[1], "0 0.500000 0.300000 0.200000 0.400000")

    def test_recognize_creates_bbox_image_and_yolo_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_img = tmp_dir / "sample.png"
            out_dir = tmp_dir / "out"
            Image.new("RGB", (300, 120), color="white").save(src_img)

            fake_item = FakePredictItem(
                {
                    "rec_texts": ["ABC"],
                    "rec_scores": [0.975],
                    "rec_polys": [[[15, 20], [135, 20], [135, 70], [15, 70]]],
                    "text_word": [["A", "B", "C"]],
                    "text_word_boxes": [[[15, 20, 50, 70], [55, 20, 90, 70], [95, 20, 135, 70]]],
                }
            )

            ocr = object.__new__(CharacterOCR)
            ocr.lang = "en"
            ocr.rec_only = False
            ocr.return_word_box = True
            ocr._engine = type("FakeEngine", (), {"predict": lambda self, _: [fake_item]})()

            res = ocr.recognize(src_img, output_dir=out_dir, box_level="both", save_yolo=True)
            self.assertEqual(res.lines[0].bbox, [15, 20, 135, 70])
            self.assertEqual(len(res.lines[0].words), 3)
            self.assertEqual(res.lines[0].words[0]["bbox"], [15, 20, 50, 70])
            self.assertTrue(Path(res.bbox_image_path).is_file())
            self.assertTrue(Path(res.yolo_path).is_file())

    def test_cli_flags_and_print_output(self) -> None:
        parser = main.build_parser()
        args = parser.parse_args(
            ["--image", "demo.png", "--box-level", "word", "--no-box-labels", "--yolo"]
        )
        self.assertEqual(args.box_level, "word")
        self.assertTrue(args.no_box_labels)
        self.assertTrue(args.yolo)

        sample_res = OCRImageResult(
            image_path="demo.png",
            full_text="HI",
            characters=["H", "I"],
            lines=[
                RecognizedLine(
                    text="HI",
                    confidence=0.95,
                    box=[[1, 2], [21, 2], [21, 12], [1, 12]],
                    bbox=[1, 2, 21, 12],
                    characters=["H", "I"],
                    words=[{"token": "HI", "box": [], "bbox": [1, 2, 21, 12]}],
                )
            ],
            bbox_image_path="output/demo_bbox.png",
            yolo_path="output/demo.txt",
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            main._print_result(sample_res)
        printed = buf.getvalue()
        self.assertIn("bbox: [1, 2, 21, 12]", printed)
        self.assertIn("Word boxes: HI:[1, 2, 21, 12]", printed)
        self.assertIn("Bounding box image: output/demo_bbox.png", printed)
        self.assertIn("YOLO labels: output/demo.txt", printed)

    def test_load_and_save_roi_boxes_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # Save and append via save_roi_boxes
            roi_file = tmp_dir / "boxes.json"
            save_roi_boxes(roi_file, [ROIBox(bbox=[10, 20, 110, 80], label="zone_a")])
            save_roi_boxes(roi_file, [[200, 30, 350, 120]], append=True)
            loaded = load_roi_boxes(roi_file)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0], ROIBox(bbox=[10, 20, 110, 80], label="zone_a"))
            self.assertEqual(loaded[1], ROIBox(bbox=[200, 30, 350, 120], label=""))

            # Alternative x/y/width/height + per-image mapping
            alt_file = tmp_dir / "alt.json"
            alt_file.write_text(
                '{"photo.png": [{"x": 5, "y": 10, "width": 50, "height": 25, "label": "hdr"}]}',
                encoding="utf-8",
            )
            per_img = load_roi_boxes(alt_file, image_path="input/photo.png")
            self.assertEqual(per_img, [ROIBox(bbox=[5, 10, 55, 35], label="hdr")])

    def test_recognize_with_roi_boxes_offsets_coordinates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_img = tmp_dir / "full.png"
            out_dir = tmp_dir / "out"
            Image.new("RGB", (500, 300), color="white").save(src_img)

            # Fake predict receives the cropped ROI image; return coords relative to crop [0..200, 0..100]
            fake_item = FakePredictItem(
                {
                    "rec_texts": ["ROI_OK"],
                    "rec_scores": [0.99],
                    "rec_polys": [[[10, 15], [120, 15], [120, 55], [10, 55]]],
                    "text_word": [["ROI_OK"]],
                    "text_word_boxes": [[[10, 15, 120, 55]]],
                }
            )

            seen_crops: list[tuple[int, int]] = []

            def fake_predict(crop_path: str):
                with Image.open(crop_path) as cropped:
                    seen_crops.append(cropped.size)
                return [fake_item]

            ocr = object.__new__(CharacterOCR)
            ocr.lang = "en"
            ocr.rec_only = False
            ocr.return_word_box = True
            ocr._engine = type("FakeEngine", (), {"predict": staticmethod(fake_predict)})()

            res = ocr.recognize(
                src_img,
                output_dir=out_dir,
                roi_boxes=[ROIBox(bbox=[100, 80, 300, 180], label="field_1")],
            )
            self.assertEqual(seen_crops, [(200, 100)])
            self.assertEqual(res.lines[0].bbox, [110, 95, 220, 135])
            self.assertEqual(res.lines[0].words[0]["bbox"], [110, 95, 220, 135])
            self.assertEqual(res.lines[0].roi_label, "field_1")
            self.assertEqual(res.roi_boxes, [{"bbox": [100, 80, 300, 180], "label": "field_1"}])
            self.assertTrue((out_dir / "full_bbox.png").is_file())
            self.assertTrue((out_dir / "full_res.json").is_file())

    def test_cli_set_box_without_images_saves_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            roi_file = tmp_dir / "boxes.json"
            with patch.object(main, "DEFAULT_INPUT_DIR", tmp_dir / "empty_input"):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = main.main(["--roi-json", str(roi_file), "--set-box", "10", "20", "110", "80", "--box-label", "box1"])
            self.assertEqual(rc, 0)
            loaded = load_roi_boxes(roi_file)
            self.assertEqual(loaded, [ROIBox(bbox=[10, 20, 110, 80], label="box1")])


if __name__ == "__main__":
    unittest.main()
