import cv2
import numpy as np
import os
import glob

CARTELLA_INPUT  = "."
CARTELLA_OUTPUT = "risultati"
MIN_AREA = 100

os.makedirs(CARTELLA_OUTPUT, exist_ok=True)

formati = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"]
immagini = []
for fmt in formati:
    immagini += glob.glob(os.path.join(CARTELLA_INPUT, fmt))

if not immagini:
    print("Nessuna immagine trovata nella cartella!")
    exit()

print(f"Trovate {len(immagini)} immagini da processare...\n")

for percorso in immagini:
    nome_file = os.path.basename(percorso)
    print(f"Processo: {nome_file}")

    img = cv2.imread(percorso)
    if img is None:
        print(f"  Errore: impossibile aprire {nome_file}")
        continue

    gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    binary  = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 4
    )

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filtrati = [c for c in contours if cv2.contourArea(c) > MIN_AREA]

    result = img.copy()
    cv2.drawContours(result, filtrati, -1, (0, 200, 80), 2)

    nome_out = os.path.join(CARTELLA_OUTPUT, "out_" + nome_file)
    cv2.imwrite(nome_out, result)
    print(f"  Contorni trovati: {len(filtrati)}  →  salvato: {nome_out}")

print(f"\nFatto! Risultati in ~/opencv_test/risultati/")
