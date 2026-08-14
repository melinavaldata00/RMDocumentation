import cv2
import os
import glob
import numpy as np
import pytesseract
from pytesseract import Output

CARTELLA = "."
OUTDIR = "hybrid_output"
MIN_AREA = 500
MIN_CONF = 40

os.makedirs(OUTDIR, exist_ok=True)

def trova_blocchi_testo(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Binarizzazione robusta
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Unisce lettere in parole / righe
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    contours = [c for c in contours if cv2.contourArea(c) > MIN_AREA]
    return binary, contours

def tessera_testo(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    data = pytesseract.image_to_data(
        gray,
        output_type=Output.DICT,
        lang="ita+eng",
        config="--oem 3 --psm 6"
    )
    boxes = []

    for i in range(len(data["text"])):
        testo = data["text"][i].strip()
        try:
            conf = float(data["conf"][i])
        except:
            conf = -1

        if testo != "" and conf >= MIN_CONF:
            x = data["left"][i]
            y = data["top"][i]
            w = data["width"][i]
            h = data["height"][i]
            boxes.append((x, y, w, h, testo, conf))

    return boxes

def filtro_contorni_con_ocr(contours, boxes):
    validi = []

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        cx1, cy1 = x, y
        cx2, cy2 = x + w, y + h

        for bx, by, bw, bh, testo, conf in boxes:
            bx1, by1 = bx, by
            bx2, by2 = bx + bw, by + bh

            inter_x1 = max(cx1, bx1)
            inter_y1 = max(cy1, by1)
            inter_x2 = min(cx2, bx2)
            inter_y2 = min(cy2, by2)

            if inter_x1 < inter_x2 and inter_y1 < inter_y2:
                validi.append(c)
                break

    return validi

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

    binary, contours = trova_blocchi_testo(img)
    boxes = tessera_testo(img)
    validi = filtro_contorni_con_ocr(contours, boxes)

    overlay = img.copy()
    outline = np.zeros_like(img)

    for c in validi:
        cv2.drawContours(overlay, [c], -1, (0, 255, 0), 2)
        cv2.drawContours(outline, [c], -1, (255, 255, 255), 2)

    print(f"{nome}: contorni={len(contours)}, OCR box={len(boxes)}, validi={len(validi)}")

    cv2.imwrite(os.path.join(OUTDIR, nome + "_binary.jpg"), binary)
    cv2.imwrite(os.path.join(OUTDIR, nome + "_outline.jpg"), outline)
    cv2.imwrite(os.path.join(OUTDIR, nome + "_overlay.jpg"), overlay)

print("Fatto. Controlla la cartella hybrid_output.")
