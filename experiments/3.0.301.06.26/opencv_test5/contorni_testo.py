import cv2
import os
import glob
import numpy as np

CARTELLA = "."
OUTDIR = "output"
MIN_AREA = 200

os.makedirs(OUTDIR, exist_ok=True)

def trova_contorni_testo(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Aumenta contrasto del testo rispetto allo sfondo
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Testo bianco su sfondo nero
    binary = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 15
    )

    # Unisce lettere vicine in parole o righe
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    return [c for c in contours if cv2.contourArea(c) > MIN_AREA]

def disegna_box(img, contours):
    out = img.copy()

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)

    return out

immagini = []
for fmt in ["*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.JPEG", "*.PNG", "*.WEBP"]:
    immagini += glob.glob(os.path.join(CARTELLA, fmt))

print("Immagini trovate:", len(immagini))

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    img = cv2.imread(percorso)

    if img is None:
        print("Errore lettura immagine:", percorso)
        continue

    contours = trova_contorni_testo(img)
    print(f"{nome}: {len(contours)} contorni trovati")

    out = disegna_box(img, contours)
    cv2.imwrite(os.path.join(OUTDIR, nome + "_contorni.jpg"), out)

print("Fatto. Controlla la cartella output.")
