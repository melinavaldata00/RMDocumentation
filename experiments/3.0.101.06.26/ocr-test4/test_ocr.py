from pathlib import Path
from PIL import Image, ImageDraw
import pytesseract
import json

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"]

images = [
    p for p in INPUT_DIR.iterdir()
    if p.suffix.lower() in image_extensions
]

if not images:
    print("Nessuna immagine trovata nella cartella input.")
    exit()

for image_path in images:
    print("\n" + "=" * 60)
    print(f"IMMAGINE: {image_path.name}")
    print("=" * 60)

    image = Image.open(image_path).convert("RGB")

    full_text = pytesseract.image_to_string(
        image,
        lang="eng"
    )

    print("TESTO RICONOSCIUTO:")
    print(full_text)

    data = pytesseract.image_to_data(
        image,
        lang="eng",
        output_type=pytesseract.Output.DICT
    )

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    words = []

    for i in range(len(data["text"])):
        word = data["text"][i].strip()

        if not word:
            continue

        try:
            confidence = float(data["conf"][i])
        except ValueError:
            confidence = -1

        if confidence < 0:
            continue

        x = data["left"][i]
        y = data["top"][i]
        w = data["width"][i]
        h = data["height"][i]

        draw.rectangle(
            [x, y, x + w, y + h],
            outline="red",
            width=2
        )

        draw.text(
            (x, max(0, y - 14)),
            word,
            fill="red"
        )

        words.append({
            "text": word,
            "confidence": confidence,
            "box": {
                "left": x,
                "top": y,
                "width": w,
                "height": h
            }
        })

    stem = image_path.stem

    annotated_path = OUTPUT_DIR / f"{stem}_annotated.jpg"
    txt_path = OUTPUT_DIR / f"{stem}.txt"
    json_path = OUTPUT_DIR / f"{stem}.json"

    annotated.save(annotated_path)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "file": image_path.name,
                "full_text": full_text,
                "words": words
            },
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Immagine annotata salvata in: {annotated_path}")
    print(f"Testo salvato in: {txt_path}")
    print(f"JSON salvato in: {json_path}")
