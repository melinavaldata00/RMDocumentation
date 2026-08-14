import cv2
import os
import glob
import numpy as np

INPUT_DIRS = [".", "../opencv_test5", "../opencv_test4/images"]
OUTDIR = "svg_output"
PREVIEW_DIR = "preview"
MIN_AREA = 80

os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

EXTS = ["*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.JPEG", "*.PNG", "*.WEBP"]

def trova_immagini():
    trovate = []
    for cartella in INPUT_DIRS:
        for ext in EXTS:
            trovate.extend(glob.glob(os.path.join(cartella, ext)))
    return sorted(list(dict.fromkeys(trovate)))

def binary_text(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    return cleaned

def contour_to_path(contour):
    pts = contour.reshape(-1, 2)
    if len(pts) < 3:
        return None

    parts = [f"M {pts[0][0]} {pts[0][1]}"]
    for x, y in pts[1:]:
        parts.append(f"L {x} {y}")
    parts.append("Z")
    return " ".join(parts)

def crea_svg(width, height, contours):
    lines = []
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
    lines.append('<rect width="100%" height="100%" fill="white"/>')

    for c in contours:
        path = contour_to_path(c)
        if path is None:
            continue
        lines.append(
            f'<path d="{path}" fill="none" stroke="black" stroke-width="1" vector-effect="non-scaling-stroke"/>'
        )

    lines.append("</svg>")
    return "\n".join(lines)

immagini = trova_immagini()
print("Immagini trovate:", len(immagini))

if not immagini:
    print("Nessuna immagine trovata. Controlla i percorsi in INPUT_DIRS.")
    raise SystemExit(1)

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    img = cv2.imread(percorso)

    if img is None:
        print("Errore lettura:", percorso)
        continue

    binary = binary_text(img)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= MIN_AREA]

    print(f"{nome}: {len(contours)} contorni vettorializzati")

    h, w = img.shape[:2]
    svg = crea_svg(w, h, contours)

    svg_path = os.path.join(OUTDIR, nome + ".svg")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg)

    preview = img.copy()
    cv2.drawContours(preview, contours, -1, (0, 255, 0), 1)
    cv2.imwrite(os.path.join(PREVIEW_DIR, nome + "_preview.jpg"), preview)

print("Fatto. Controlla svg_output e preview.")
