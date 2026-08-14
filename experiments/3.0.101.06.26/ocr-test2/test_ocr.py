from pathlib import Path
from paddleocr import PaddleOCR

input_dir = Path("./input")
output_dir = Path("./output")
output_dir.mkdir(exist_ok=True)

ocr = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=True,
    text_detection_model_dir="./models/PP-OCRv5_server_det_infer"
)

image_extensions = [".jpg", ".jpeg", ".png", ".webp"]

images = [
    file for file in input_dir.iterdir()
    if file.suffix.lower() in image_extensions
]

print(f"Found {len(images)} images.")

for image_path in images:
    print(f"\nProcessing: {image_path.name}")

    result = ocr.predict(str(image_path))

    image_output_dir = output_dir / image_path.stem
    image_output_dir.mkdir(exist_ok=True)

    for res in result:
        res.print()
        res.save_to_img(str(image_output_dir))
        res.save_to_json(str(image_output_dir))

print("\nDone.")
