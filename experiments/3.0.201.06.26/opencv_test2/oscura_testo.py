import cv2
import numpy as np
import os, glob

CARTELLA = "."
MIN_AREA = 200
os.makedirs("oscurati", exist_ok=True)

def trova_contorni(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    binary = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 4
    )
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [c for c in contours if cv2.contourArea(c) > MIN_AREA]

def metodo_nero(img, contours):
    out = img.copy()
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        cv2.rectangle(out, (x,y), (x+w,y+h), (0,0,0), -1)
    return out

def metodo_blur(img, contours):
    out = img.copy()
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        out[y:y+h, x:x+w] = cv2.GaussianBlur(
            out[y:y+h, x:x+w], (51,51), 30
        )
    return out

def metodo_pixel(img, contours, blocco=15):
    out = img.copy()
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        zona = out[y:y+h, x:x+w]
        p = cv2.resize(zona,
            (max(1,w//blocco), max(1,h//blocco)),
            interpolation=cv2.INTER_LINEAR)
        out[y:y+h, x:x+w] = cv2.resize(
            p, (w,h), interpolation=cv2.INTER_NEAREST)
    return out

immagini = []
for fmt in ["*.jpg","*.jpeg","*.png","*.JPG","*.PNG"]:
    immagini += glob.glob(os.path.join(CARTELLA, fmt))

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    img = cv2.imread(percorso)
    if img is None:
        continue
    contours = trova_contorni(img)
    print(nome + ": " + str(len(contours)) + " zone trovate")
    cv2.imwrite("oscurati/" + nome + "_nero.jpg",  metodo_nero(img, contours))
    cv2.imwrite("oscurati/" + nome + "_blur.jpg",  metodo_blur(img, contours))
    cv2.imwrite("oscurati/" + nome + "_pixel.jpg", metodo_pixel(img, contours))

print("Fatto! Apri la cartella oscurati per vedere i risultati")
