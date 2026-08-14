import cv2
import os
import glob
import numpy as np

CARTELLA = "."
OUTDIR = "outline_output"
os.makedirs(OUTDIR, exist_ok=True)

def estrai_outline(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Aumenta il contrasto locale se serve
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # Testo nero su sfondo bianco, oppure inverti se necessario
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Piccola pulizia del rumore
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # Trova i contorni delle lettere
    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Disegna solo l'outline del testo
    out = np.zeros_like(img)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 1)

    # Variante: outline sovrapposto all'immagine originale
    overlay = img.copy()
    cv2.drawContours(overlay, contours, -1, (0, 255, 0), 1)

    return cleaned, out, overlay, len(contours)

immagini = []
for fmt in ["*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.JPEG", "*.PNG", "*.WEBP"]:
    immagini += glob.glob(os.path.join(CARTELLA, fmt))

print("Immagini trovate:", len(immagini))

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    img = cv2.imread(percorso)

    if img is None:
        print("Errore lettura:", percorso)
        continue

    cleaned, outline, overlay, n = estrai_outline(img)
    print(f"{nome}: {n} contorni trovati")

    cv2.imwrite(os.path.join(OUTDIR, nome + "_binary.jpg"), cleaned)
    cv2.imwrite(os.path.join(OUTDIR, nome + "_outline.jpg"), outline)
    cv2.imwrite(os.path.join(OUTDIR, nome + "_overlay.jpg"), overlay)

print("Fatto. Controlla la cartella outline_output.")
