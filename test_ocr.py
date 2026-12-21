from paddleocr import PaddleOCR

ocr = PaddleOCR(
    lang="en",
    use_textline_orientation=True,
    enable_mkldnn=False
)

results = ocr.predict("input/test.webp")

print("\n========== OCR RESULTS ==========\n")

for result in results:
    for text, score in zip(result["rec_texts"], result["rec_scores"]):
        print(f"Text       : {text}")
        print(f"Confidence : {score:.2%}")
        print("--------------------------------")