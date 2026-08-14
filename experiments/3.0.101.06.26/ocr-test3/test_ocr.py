from paddleocr import TextRecognition
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models" / "PP-OCRv5_server_rec_infer"

OUTPUT_DIR.mkdir(exist_ok=True)

rec_model = TextRecognition(
    model_dir=str(MODEL_DIR)
)

image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

images = [
    p for p in INPUT_DIR.iterdir()
    if p.suffix.lower() in image_extensions
]

if not images:
    print("Nessuna immagine trovata nella cartella input.")
    exit()

for image_path in images:
    print(f"\nAnalizzo: {image_path.name}")

    results = rec_model.predict(
        input=str(image_path),
        batch_size=1
    )

    for result in results:
        result.print()

        stem = image_path.stem
        result.save_to_json(save_path=str(OUTPUT_DIR / f"{stem}.json"))
        result.save_to_img(save_path=str(OUTPUT_DIR))
