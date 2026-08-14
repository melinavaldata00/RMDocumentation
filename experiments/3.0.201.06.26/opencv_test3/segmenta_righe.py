import cv2
import numpy as np
import os, glob

CARTELLA = "."
os.makedirs("segmentate", exist_ok=True)

def segmenta_righe(percorso):
    nome = os.path.splitext(os.path.basename(percorso))[0]
    img = cv2.imread(percorso)
    if img is None:
        print("Errore: " + percorso)
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Binarizzazione: testo nero su sfondo bianco
    binary = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 4
    )

    # Proiezione orizzontale: somma pixel bianchi per ogni riga
    proiezione = np.sum(binary, axis=1)

    # Trova le righe: dove la proiezione supera una soglia
    SOGLIA = 50
    in_riga = False
    righe = []
    inizio = 0

    for y, valore in enumerate(proiezione):
        if not in_riga and valore > SOGLIA:
            in_riga = True
            inizio = y
        elif in_riga and valore <= SOGLIA:
            in_riga = False
            altezza = y - inizio
            if altezza > 5:  # ignora righe troppo sottili
                righe.append((inizio, y))

    print(nome + ": trovate " + str(len(righe)) + " righe")

    # Disegna le righe sull'immagine originale
    risultato = img.copy()
    for i, (y1, y2) in enumerate(righe):
        # Rettangolo colorato attorno alla riga
        cv2.rectangle(risultato, (0, y1), (img.shape[1], y2), (0, 180, 80), 2)
        # Numero riga
        cv2.putText(risultato, str(i+1), (4, y1+14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 120, 200), 1)

    # Salva immagine con righe evidenziate
    cv2.imwrite("segmentate/" + nome + "_righe.jpg", risultato)

    # Salva ogni riga come immagine separata
    PADDING = 3
    for i, (y1, y2) in enumerate(righe):
        y1p = max(0, y1 - PADDING)
        y2p = min(img.shape[0], y2 + PADDING)
        riga_img = img[y1p:y2p, :]
        cv2.imwrite("segmentate/" + nome + "_riga_" + str(i+1).zfill(2) + ".jpg", riga_img)

    # Salva anche la proiezione come grafico
    grafico = np.ones((img.shape[0], 300, 3), dtype=np.uint8) * 245
    max_val = max(proiezione) if max(proiezione) > 0 else 1
    for y, val in enumerate(proiezione):
        larghezza = int((val / max_val) * 280)
        cv2.line(grafico, (0, y), (larghezza, y), (52, 152, 219), 1)
    for y1, y2 in righe:
        cv2.rectangle(grafico, (0, y1), (299, y2), (0, 180, 80), 1)
    cv2.imwrite("segmentate/" + nome + "_proiezione.jpg", grafico)

    print("  -> segmentate/" + nome + "_righe.jpg  (righe evidenziate)")
    print("  -> segmentate/" + nome + "_proiezione.jpg  (grafico proiezione)")
    print("  -> " + str(len(righe)) + " file riga_XX.jpg individuali")

# Processa tutte le immagini
immagini = []
for fmt in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"]:
    immagini += glob.glob(os.path.join(CARTELLA, fmt))

if not immagini:
    print("Nessuna immagine trovata! Copia le tue immagini in opencv_test3")
else:
    for p in immagini:
        segmenta_righe(p)
    print("")
    print("Fatto! Apri la cartella segmentate per vedere i risultati")
    print("Ogni immagine ha prodotto:")
    print("  _righe.jpg       -> righe evidenziate in verde")
    print("  _proiezione.jpg  -> grafico della proiezione orizzontale")
    print("  _riga_XX.jpg     -> ogni riga ritagliata separatamente")
