import cv2, numpy as np, os, glob

os.makedirs("contorni", exist_ok=True)
immagini = []
for fmt in ["*.jpg","*.jpeg","*.png"]:
    immagini += glob.glob(fmt)

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    print("processo: " + nome)
    img = cv2.imread(percorso)
    h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3,3), 0)
    binary = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 4
    )

    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )

    # --- foglio 1: outline puri su bianco ---
    # solo la linea del contorno, nessun riempimento
    outline = np.ones((h,w,3), dtype=np.uint8) * 255
    for c in contours:
        area = cv2.contourArea(c)
        if area < 20: continue  # filtra rumore minimo
        cv2.drawContours(outline, [c], -1, (0,0,0), 1)

    # --- foglio 2: outline con spessore proporzionale all'area ---
    # forme grandi = linea più spessa, forme piccole = linea sottile
    outline_weighted = np.ones((h,w,3), dtype=np.uint8) * 255
    aree = [cv2.contourArea(c) for c in contours]
    max_area = max(aree) if aree else 1
    for c in contours:
        area = cv2.contourArea(c)
        if area < 20: continue
        spessore = max(1, int((area / max_area) * 4))
        cv2.drawContours(outline_weighted, [c], -1, (0,0,0), spessore)

    # --- foglio 3: solo i contorni esterni (gerarchia livello 0) ---
    # la macchina vede solo la forma esterna, ignora i dettagli interni
    esterni = np.ones((h,w,3), dtype=np.uint8) * 255
    if hierarchy is not None:
        for idx, c in enumerate(contours):
            area = cv2.contourArea(c)
            if area < 30: continue
            # hierarchy[0][idx][3] == -1 significa contorno senza genitore
            if hierarchy[0][idx][3] == -1:
                cv2.drawContours(esterni, [c], -1, (0,0,0), 1)

    # --- tavola comparativa ---
    gap = 20
    comp = np.ones((h+50, w*4+gap*3, 3), dtype=np.uint8) * 255
    comp[:h, :w] = img
    comp[:h, w+gap : w*2+gap] = outline
    comp[:h, w*2+gap*2 : w*3+gap*2] = outline_weighted
    comp[:h, w*3+gap*3 :] = esterni

    f = cv2.FONT_HERSHEY_SIMPLEX
    etichette = ["originale","contorni puri","contorni pesati","solo esterni"]
    for i, et in enumerate(etichette):
        cv2.putText(comp, et, (i*(w+gap)+6, h+30), f, 0.45, (160,160,160), 1)

    cv2.imwrite("contorni/"+nome+"_contorni.jpg", comp)

    # salva anche ogni foglio separato
    cv2.imwrite("contorni/"+nome+"_01_originale.jpg", img)
    cv2.imwrite("contorni/"+nome+"_02_outline_puri.jpg", outline)
    cv2.imwrite("contorni/"+nome+"_03_outline_pesati.jpg", outline_weighted)
    cv2.imwrite("contorni/"+nome+"_04_solo_esterni.jpg", esterni)

    print("  salvato in contorni/")

print("\nFatto! Apri la cartella contorni")
