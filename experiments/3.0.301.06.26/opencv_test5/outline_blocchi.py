import cv2
import os
import glob
import numpy as np

CARTELLA = "."
OUTDIR = "outline_blocchi"
MIN_AREA = 500

os.makedirs(OUTDIR, exist_ok=True)

def outline_blocchi_testo(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Binarizzazione robusta
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Unisce lettere in parole / righe
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    # Trova contorni dei blocchi
    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Filtra contorni piccoli
    contours = [c for c in contours if cv2.contourArea(c) > MIN_AREA]

    # Output nero
    outline = np.zeros_like(img)

    # Overlay su immagine
    overlay = img.copy()

    for c in contours:
        cv2.drawContours(outline, [c], -1, (255,255,255), 2)
        cv2.drawContours(overlay, [c], -1, (0,255,0), 2)

    return outline, overlay, len(contours)

immagini = []
for fmt in ["*.jpg","*.jpeg","*.png","*.webp","*.JPG","*.PNG","*.WEBP"]:
    immagini += glob.glob(os.path.join(CARTELLA, fmt))

print("Immagini trovate:", len(immagini))

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    img = cv2.imread(percorso)

    if img is None:
        print("Errore:", percorso)
        continue

    outline, overlay, n = outline_blocchi_testo(img)
    print(f"{nome}: {n} blocchi trovati")

    cv2.imwrite(os.path.join(OUTDIR, nome + "_outline.jpg"), outline)
    cv2.imwrite(os.path.join(OUTDIR, nome + "_overlay.jpg"), overlay)

print("Fatto. Controlla la cartella outline_blocchi.")
