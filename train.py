
"""
Pretrained PaddleOCR 3.8.0 Model Initialization

This project uses pretrained PaddleOCR models directly.
No custom training or fine-tuning is performed.
"""

import os

os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

from paddleocr import PaddleOCR


def load_model():
    print("=" * 55)
    print("PRETRAINED PADDLEOCR MODEL INITIALIZATION")
    print("=" * 55)

    model = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        return_word_box=True,
        enable_mkldnn=False
    )

    print("PaddleOCR model initialized successfully.")
    print("Model type: Pretrained detection + recognition pipeline")
    print("Custom training: Not performed")

    return model


if __name__ == "__main__":
    ocr_model = load_model()
    print("\nModel is ready for OCR inference.")
