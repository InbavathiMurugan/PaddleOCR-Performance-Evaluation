"""Core character and text recognition engine powered by PaddleOCR."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Disable oneDNN/MKLDNN by default on CPU to avoid PIR attribute errors in Paddle 3.3+,
# and skip slow remote model-source checks when local cached models are available.
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

from paddleocr import PaddleOCR, TextRecognition
from PIL import Image, ImageDraw, ImageFont


@dataclass
class ROIBox:
    """Region-of-interest bounding box in [x1, y1, x2, y2] pixel coordinates."""

    bbox: list[int]
    label: str = ""


@dataclass
class RecognizedLine:
    """Represents one detected text/character line and its confidence."""

    text: str
    confidence: float
    box: list[list[int]] = field(default_factory=list)
    bbox: list[int] = field(default_factory=list)
    characters: list[str] = field(default_factory=list)
    words: list[dict[str, Any]] = field(default_factory=list)
    roi_label: str = ""


@dataclass
class OCRImageResult:
    """Structured OCR output for a single image."""

    image_path: str
    full_text: str
    characters: list[str]
    lines: list[RecognizedLine]
    bbox_image_path: str | None = None
    yolo_path: str | None = None
    roi_boxes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert the result to a JSON-serializable dictionary."""
        data: dict[str, Any] = {
            "image_path": self.image_path,
            "full_text": self.full_text,
            "characters": self.characters,
            "lines": [asdict(line) for line in self.lines],
        }
        if self.roi_boxes:
            data["roi_boxes"] = self.roi_boxes
        if self.bbox_image_path is not None:
            data["bbox_image_path"] = self.bbox_image_path
        if self.yolo_path is not None:
            data["yolo_path"] = self.yolo_path
        return data


def _to_int_box(poly: Any) -> list[list[int]]:
    """Convert polygon or [x1, y1, x2, y2] box coordinates to plain Python integer lists."""
    if poly is None:
        return []
    coords = poly.tolist() if hasattr(poly, "tolist") else list(poly)
    if not coords:
        return []
    if isinstance(coords[0], (int, float)):
        x1, y1, x2, y2 = (int(round(float(v))) for v in coords[:4])
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return [[int(round(float(x))), int(round(float(y)))] for x, y in coords]


def _poly_to_bbox(box: list[list[int]]) -> list[int]:
    """Compute an axis-aligned [x1, y1, x2, y2] bounding box from polygon points."""
    if not box:
        return []
    xs = [pt[0] for pt in box]
    ys = [pt[1] for pt in box]
    return [min(xs), min(ys), max(xs), max(ys)]


def _normalize_xyxy(x1: float, y1: float, x2: float, y2: float) -> list[int]:
    """Return sorted integer [x1, y1, x2, y2] coordinates."""
    ix1, ix2 = sorted((int(round(float(x1))), int(round(float(x2)))))
    iy1, iy2 = sorted((int(round(float(y1))), int(round(float(y2)))))
    return [ix1, iy1, ix2, iy2]


def _parse_single_roi(entry: Any) -> ROIBox:
    """Parse one ROI bounding box entry from common JSON representations."""
    if isinstance(entry, ROIBox):
        return ROIBox(bbox=_normalize_xyxy(*entry.bbox[:4]), label=entry.label)

    if isinstance(entry, list):
        if len(entry) >= 4 and all(isinstance(v, (int, float)) for v in entry[:4]):
            return ROIBox(bbox=_normalize_xyxy(*entry[:4]))
        if len(entry) >= 2 and all(
            isinstance(pt, (list, tuple)) and len(pt) >= 2 for pt in entry
        ):
            bbox = _poly_to_bbox([[int(round(float(pt[0]))), int(round(float(pt[1])))] for pt in entry])
            if len(bbox) == 4:
                return ROIBox(bbox=bbox)
        raise ValueError(f"Unsupported ROI box list format: {entry!r}")

    if isinstance(entry, dict):
        label = str(entry.get("label", "") or "")
        for key in ("bbox", "box"):
            if key in entry:
                parsed = _parse_single_roi(entry[key])
                return ROIBox(bbox=parsed.bbox, label=label or parsed.label)
        if "points" in entry:
            parsed = _parse_single_roi(entry["points"])
            return ROIBox(bbox=parsed.bbox, label=label or parsed.label)
        if all(k in entry for k in ("x1", "y1", "x2", "y2")):
            return ROIBox(
                bbox=_normalize_xyxy(entry["x1"], entry["y1"], entry["x2"], entry["y2"]),
                label=label,
            )
        if all(k in entry for k in ("x", "y")) and (
            ("width" in entry and "height" in entry) or ("w" in entry and "h" in entry)
        ):
            w = entry.get("width", entry.get("w"))
            h = entry.get("height", entry.get("h"))
            return ROIBox(
                bbox=_normalize_xyxy(entry["x"], entry["y"], float(entry["x"]) + float(w), float(entry["y"]) + float(h)),
                label=label,
            )

    raise ValueError(f"Unsupported ROI box entry: {entry!r}")


def _parse_roi_collection(raw: Any) -> list[ROIBox]:
    """Parse a list, single box, or polygon into a list of ROIBox objects."""
    if raw is None:
        return []
    if isinstance(raw, dict):
        return [_parse_single_roi(raw)]
    if isinstance(raw, list):
        if not raw:
            return []
        if len(raw) == 4 and all(isinstance(v, (int, float)) for v in raw):
            return [_parse_single_roi(raw)]
        if all(isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(v, (int, float)) for v in pt) for pt in raw):
            return [_parse_single_roi(raw)]
        return [_parse_single_roi(item) for item in raw]
    raise ValueError(f"Unsupported ROI JSON content: {raw!r}")


def load_roi_boxes(json_path: str | Path, image_path: str | Path | None = None) -> list[ROIBox]:
    """Load region-of-interest bounding boxes from a JSON file."""
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"ROI JSON file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if image_path is not None:
            img = Path(image_path)
            images_map = data.get("images") if isinstance(data.get("images"), dict) else data
            for key in (str(img), img.name, img.stem):
                if key in images_map:
                    return _parse_roi_collection(images_map[key])

        for container_key in ("boxes", "regions", "rois", "shapes"):
            if container_key in data:
                return _parse_roi_collection(data[container_key])

        if any(k in data for k in ("bbox", "box", "x1", "x")):
            return [_parse_single_roi(data)]
        if "default" in data:
            return _parse_roi_collection(data["default"])
        return []

    return _parse_roi_collection(data)


def save_roi_boxes(
    json_path: str | Path,
    boxes: list[ROIBox | list[int]],
    append: bool = False,
) -> Path:
    """Save ROI bounding boxes into a JSON file."""
    target = Path(json_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    existing_boxes: list[Any] = []
    description = (
        "Add bounding boxes as [x1, y1, x2, y2] or "
        '{"bbox": [x1, y1, x2, y2], "label": "name"} under "boxes". '
        "Leave empty [] to scan the full image."
    )
    if target.is_file():
        current = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(current, dict):
            description = str(current.get("description", description))
            if append:
                existing_boxes = [
                    {"bbox": r.bbox, "label": r.label} if r.label else r.bbox
                    for r in load_roi_boxes(target)
                ]
        elif append:
            existing_boxes = [
                {"bbox": r.bbox, "label": r.label} if r.label else r.bbox
                for r in load_roi_boxes(target)
            ]

    formatted_new = []
    for item in boxes:
        roi = _parse_single_roi(item)
        formatted_new.append({"bbox": roi.bbox, "label": roi.label} if roi.label else roi.bbox)

    payload = {
        "description": description,
        "boxes": existing_boxes + formatted_new if append else formatted_new,
    }
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target


def _offset_lines(lines: list[RecognizedLine], roi: ROIBox) -> list[RecognizedLine]:
    """Shift cropped-ROI OCR coordinates back to full-image coordinates."""
    rx1, ry1, rx2, ry2 = roi.bbox
    shifted: list[RecognizedLine] = []
    for line in lines:
        if line.box:
            new_box = [[pt[0] + rx1, pt[1] + ry1] for pt in line.box]
            new_bbox = _poly_to_bbox(new_box)
        elif line.bbox:
            new_bbox = [line.bbox[0] + rx1, line.bbox[1] + ry1, line.bbox[2] + rx1, line.bbox[3] + ry1]
            new_box = [
                [new_bbox[0], new_bbox[1]],
                [new_bbox[2], new_bbox[1]],
                [new_bbox[2], new_bbox[3]],
                [new_bbox[0], new_bbox[3]],
            ]
        else:
            new_bbox = [rx1, ry1, rx2, ry2]
            new_box = [[rx1, ry1], [rx2, ry1], [rx2, ry2], [rx1, ry2]]

        new_words: list[dict[str, Any]] = []
        for word in line.words:
            w_box = [[pt[0] + rx1, pt[1] + ry1] for pt in (word.get("box") or [])]
            w_bbox = word.get("bbox") or []
            if w_box:
                shifted_w_bbox = _poly_to_bbox(w_box)
            elif len(w_bbox) == 4:
                shifted_w_bbox = [w_bbox[0] + rx1, w_bbox[1] + ry1, w_bbox[2] + rx1, w_bbox[3] + ry1]
            else:
                shifted_w_bbox = []
            new_words.append({"token": word.get("token", ""), "box": w_box, "bbox": shifted_w_bbox})

        shifted.append(
            RecognizedLine(
                text=line.text,
                confidence=line.confidence,
                box=new_box,
                bbox=new_bbox,
                characters=list(line.characters),
                words=new_words,
                roi_label=roi.label,
            )
        )
    return shifted


def _extract_word_entries(
    word_tokens: list[str] | None,
    word_boxes: Any | None,
) -> list[dict[str, Any]]:
    """Pair word/character tokens with their bounding boxes when available."""
    if not word_tokens:
        return []

    entries: list[dict[str, Any]] = []
    boxes = word_boxes if word_boxes is not None else []
    for idx, token in enumerate(word_tokens):
        if not token or token.isspace():
            continue
        box = _to_int_box(boxes[idx]) if idx < len(boxes) else []
        entries.append({"token": token, "box": box, "bbox": _poly_to_bbox(box)})
    return entries


class CharacterOCR:
    """Simple wrapper around PaddleOCR for character and text recognition."""

    def __init__(
        self,
        lang: str = "en",
        rec_only: bool = False,
        return_word_box: bool = True,
        enable_mkldnn: bool = False,
    ) -> None:
        """Initialize the PaddleOCR pipeline or recognition-only model."""
        self.lang = lang
        self.rec_only = rec_only
        self.return_word_box = return_word_box

        if rec_only:
            self._engine = TextRecognition(enable_mkldnn=enable_mkldnn)
        else:
            self._engine = PaddleOCR(
                lang=lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                return_word_box=return_word_box,
                enable_mkldnn=enable_mkldnn,
            )

    def recognize(
        self,
        image_path: str | Path,
        output_dir: str | Path | None = None,
        box_level: str = "both",
        show_box_labels: bool = True,
        save_yolo: bool = False,
        roi_boxes: list[ROIBox | list[int]] | None = None,
    ) -> OCRImageResult:
        """Run OCR on an image (or specific ROI bounding boxes) and return structured results."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")

        if roi_boxes:
            return self._recognize_rois(
                path,
                roi_boxes=roi_boxes,
                output_dir=output_dir,
                box_level=box_level,
                show_box_labels=show_box_labels,
                save_yolo=save_yolo,
            )

        raw_results = list(self._engine.predict(str(path)))
        result = (
            self._parse_rec_only(path, raw_results)
            if self.rec_only
            else self._parse_full_ocr(path, raw_results)
        )

        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            for item in raw_results:
                item.save_to_img(str(out_path))
                item.save_to_json(str(out_path))

            if not self.rec_only:
                bbox_img = draw_bounding_boxes(
                    path,
                    result,
                    out_path / f"{path.stem}_bbox.png",
                    box_level=box_level,
                    show_labels=show_box_labels,
                )
                result.bbox_image_path = str(bbox_img)
                if save_yolo:
                    yolo_file = export_yolo_bboxes(
                        path,
                        result,
                        out_path / f"{path.stem}.txt",
                        box_level="word" if box_level == "word" else "line",
                    )
                    result.yolo_path = str(yolo_file)

        return result

    def _recognize_rois(
        self,
        path: Path,
        roi_boxes: list[ROIBox | list[int]],
        output_dir: str | Path | None = None,
        box_level: str = "both",
        show_box_labels: bool = True,
        save_yolo: bool = False,
    ) -> OCRImageResult:
        """Crop each ROI bounding box, run OCR inside it, and map coordinates back."""
        with Image.open(path) as src:
            img = src.convert("RGB")
            img_w, img_h = img.size

        clamped_rois: list[ROIBox] = []
        for idx, raw_roi in enumerate(roi_boxes, start=1):
            roi = _parse_single_roi(raw_roi)
            x1 = max(0, min(roi.bbox[0], img_w))
            y1 = max(0, min(roi.bbox[1], img_h))
            x2 = max(0, min(roi.bbox[2], img_w))
            y2 = max(0, min(roi.bbox[3], img_h))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(
                    f"ROI #{idx} {roi.bbox} has zero area inside image dimensions {img_w}x{img_h}."
                )
            clamped_rois.append(ROIBox(bbox=[x1, y1, x2, y2], label=roi.label or f"roi_{idx}"))

        all_lines: list[RecognizedLine] = []
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for idx, roi in enumerate(clamped_rois, start=1):
                crop_path = tmp_dir / f"{path.stem}_roi_{idx}.png"
                img.crop(tuple(roi.bbox)).save(crop_path)
                raw_results = list(self._engine.predict(str(crop_path)))
                crop_res = (
                    self._parse_rec_only(crop_path, raw_results)
                    if self.rec_only
                    else self._parse_full_ocr(crop_path, raw_results)
                )
                all_lines.extend(_offset_lines(crop_res.lines, roi))

        result = OCRImageResult(
            image_path=str(path),
            full_text="\n".join(line.text for line in all_lines),
            characters=[ch for line in all_lines for ch in line.characters],
            lines=all_lines,
            roi_boxes=[{"bbox": r.bbox, "label": r.label} for r in clamped_rois],
        )

        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            bbox_img = draw_bounding_boxes(
                path,
                result,
                out_path / f"{path.stem}_bbox.png",
                box_level=box_level,
                show_labels=show_box_labels,
            )
            result.bbox_image_path = str(bbox_img)
            json_file = out_path / f"{path.stem}_res.json"
            json_file.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
            if save_yolo:
                yolo_file = export_yolo_bboxes(
                    path,
                    result,
                    out_path / f"{path.stem}.txt",
                    box_level="word" if box_level == "word" else "line",
                )
                result.yolo_path = str(yolo_file)

        return result

    def _parse_rec_only(self, path: Path, raw_results: list[Any]) -> OCRImageResult:
        """Parse output from PaddleOCR's TextRecognition model."""
        lines: list[RecognizedLine] = []
        for item in raw_results:
            text = str(item.get("rec_text", "") or "")
            score = float(item.get("rec_score", 0.0) or 0.0)
            if text:
                chars = [ch for ch in text if not ch.isspace()]
                lines.append(
                    RecognizedLine(text=text, confidence=round(score, 4), characters=chars)
                )

        full_text = "\n".join(line.text for line in lines)
        all_chars = [ch for line in lines for ch in line.characters]
        return OCRImageResult(
            image_path=str(path),
            full_text=full_text,
            characters=all_chars,
            lines=lines,
        )

    def _parse_full_ocr(self, path: Path, raw_results: list[Any]) -> OCRImageResult:
        """Parse output from PaddleOCR's end-to-end detection + recognition pipeline."""
        lines: list[RecognizedLine] = []
        for item in raw_results:
            texts = item.get("rec_texts")
            scores = item.get("rec_scores")
            polys = item.get("rec_polys")
            word_lists = item.get("text_word")
            word_box_lists = item.get("text_word_boxes")

            texts = texts if texts is not None else []
            scores = scores if scores is not None else []
            polys = polys if polys is not None else []
            word_lists = word_lists if word_lists is not None else []
            word_box_lists = word_box_lists if word_box_lists is not None else []

            for idx, text in enumerate(texts):
                score = float(scores[idx]) if idx < len(scores) else 0.0
                box = _to_int_box(polys[idx]) if idx < len(polys) else []
                bbox = _poly_to_bbox(box)
                word_tokens = word_lists[idx] if idx < len(word_lists) else None
                word_boxes = word_box_lists[idx] if idx < len(word_box_lists) else None
                chars = [ch for ch in str(text) if not ch.isspace()]
                lines.append(
                    RecognizedLine(
                        text=str(text),
                        confidence=round(score, 4),
                        box=box,
                        bbox=bbox,
                        characters=chars,
                        words=_extract_word_entries(word_tokens, word_boxes),
                    )
                )

        full_text = "\n".join(line.text for line in lines)
        all_chars = [ch for line in lines for ch in line.characters]
        return OCRImageResult(
            image_path=str(path),
            full_text=full_text,
            characters=all_chars,
            lines=lines,
        )


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType font on Windows/Linux, falling back to Pillow default."""
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for font_path in candidates:
        if font_path.is_file():
            return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def generate_sample_image(output_path: str | Path) -> Path:
    """Generate a clean sample image with letters, digits, and words for OCR testing."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    img = Image.new("RGB", (760, 260), color="white")
    draw = ImageDraw.Draw(img)
    title_font = _load_font(40)
    body_font = _load_font(36)

    draw.text((35, 30), "A B C D E F G H I J K", fill="black", font=title_font)
    draw.text((35, 105), "0 1 2 3 4 5 6 7 8 9", fill="black", font=body_font)
    draw.text((35, 180), "PaddleOCR Character Recognition", fill="black", font=body_font)

    img.save(target)
    return target


def _draw_box_outline(
    draw: ImageDraw.ImageDraw,
    box: list[list[int]],
    bbox: list[int],
    color: tuple[int, int, int],
    width: int,
) -> list[int]:
    """Draw a polygon or axis-aligned box and return its [x1, y1, x2, y2] bounds."""
    if len(box) >= 3:
        draw.polygon([(pt[0], pt[1]) for pt in box], outline=color, width=width)
        return bbox if len(bbox) == 4 else _poly_to_bbox(box)
    if len(bbox) == 4:
        draw.rectangle(bbox, outline=color, width=width)
        return bbox
    return []


def _draw_label_tag(
    draw: ImageDraw.ImageDraw,
    anchor_bbox: list[int],
    label: str,
    bg_color: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    img_size: tuple[int, int],
) -> None:
    """Render a compact label pill anchored just above (or inside) a bounding box."""
    if len(anchor_bbox) != 4 or not label:
        return
    x1, y1, _, _ = anchor_bbox
    img_w, img_h = img_size
    pad_x, pad_y = 4, 2
    tb = draw.textbbox((0, 0), label, font=font)
    text_w = tb[2] - tb[0]
    text_h = tb[3] - tb[1]
    tag_w = text_w + 2 * pad_x
    tag_h = text_h + 2 * pad_y

    tag_x1 = max(0, min(x1, max(0, img_w - tag_w)))
    tag_y1 = y1 - tag_h - 1 if y1 - tag_h - 1 >= 0 else min(y1 + 1, max(0, img_h - tag_h))
    draw.rectangle(
        [tag_x1, tag_y1, tag_x1 + tag_w, tag_y1 + tag_h],
        fill=bg_color,
    )
    draw.text((tag_x1 + pad_x - tb[0], tag_y1 + pad_y - tb[1]), label, fill="white", font=font)


def draw_bounding_boxes(
    image_path: str | Path,
    result: OCRImageResult,
    output_path: str | Path,
    box_level: str = "both",
    show_labels: bool = True,
) -> Path:
    """Draw line and/or word bounding boxes onto a copy of the source image."""
    if box_level not in {"line", "word", "both"}:
        raise ValueError(f"Unsupported box_level {box_level!r}; expected 'line', 'word', or 'both'.")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(image_path) as src:
        img = src.convert("RGB")

    draw = ImageDraw.Draw(img)
    font_size = max(12, min(22, img.width // 45))
    font = _load_font(font_size)
    line_width = max(2, img.width // 350)
    word_width = max(1, img.width // 600)
    line_color = (0, 175, 65)
    word_color = (30, 120, 255)
    roi_color = (255, 130, 0)

    for idx, roi in enumerate(result.roi_boxes, start=1):
        roi_bbox = roi.get("bbox") or []
        if len(roi_bbox) == 4:
            _draw_box_outline(draw, [], roi_bbox, roi_color, max(2, line_width))
            if show_labels:
                roi_name = roi.get("label") or f"roi_{idx}"
                _draw_label_tag(draw, roi_bbox, f"ROI: {roi_name}", roi_color, font, img.size)

    for idx, line in enumerate(result.lines, start=1):
        if box_level in {"word", "both"}:
            for word in line.words:
                w_box = word.get("box") or []
                w_bbox = word.get("bbox") or _poly_to_bbox(w_box)
                bounds = _draw_box_outline(draw, w_box, w_bbox, word_color, word_width)
                if show_labels and box_level == "word" and bounds:
                    _draw_label_tag(draw, bounds, str(word.get("token", "")), word_color, font, img.size)

        if box_level in {"line", "both"}:
            bounds = _draw_box_outline(draw, line.box, line.bbox, line_color, line_width)
            if show_labels and bounds:
                preview = line.text if len(line.text) <= 40 else f"{line.text[:37]}..."
                label = f"[{idx}] {preview} ({line.confidence:.0%})"
                _draw_label_tag(draw, bounds, label, line_color, font, img.size)

    img.save(target)
    return target


def export_yolo_bboxes(
    image_path: str | Path,
    result: OCRImageResult,
    output_path: str | Path,
    box_level: str = "line",
    class_id: int = 0,
) -> Path:
    """Export normalized YOLO bounding boxes (<class_id> <xc> <yc> <w> <h>) to a .txt file."""
    if box_level not in {"line", "word"}:
        raise ValueError(f"Unsupported YOLO box_level {box_level!r}; expected 'line' or 'word'.")

    with Image.open(image_path) as src:
        width, height = src.size

    raw_boxes: list[list[int]] = []
    for line in result.lines:
        if box_level == "word" and line.words:
            for word in line.words:
                w_bbox = word.get("bbox") or _poly_to_bbox(word.get("box") or [])
                if len(w_bbox) == 4:
                    raw_boxes.append(w_bbox)
        else:
            l_bbox = line.bbox or _poly_to_bbox(line.box)
            if len(l_bbox) == 4:
                raw_boxes.append(l_bbox)

    yolo_lines: list[str] = []
    for x1, y1, x2, y2 in raw_boxes:
        cx1 = max(0.0, min(float(x1), float(width)))
        cy1 = max(0.0, min(float(y1), float(height)))
        cx2 = max(0.0, min(float(x2), float(width)))
        cy2 = max(0.0, min(float(y2), float(height)))
        if cx2 <= cx1 or cy2 <= cy1 or width <= 0 or height <= 0:
            continue
        xc = ((cx1 + cx2) / 2.0) / width
        yc = ((cy1 + cy2) / 2.0) / height
        bw = (cx2 - cx1) / width
        bh = (cy2 - cy1) / height
        yolo_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
    return target
