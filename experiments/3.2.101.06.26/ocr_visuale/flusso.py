import cv2, numpy as np, os, glob

os.makedirs("flusso", exist_ok=True)

immagini = []
for fmt in ["*.jpg","*.jpeg","*.png"]:
    immagini += glob.glob(fmt)

def disegna_flusso(img_array, passo=20, scala=12):
    h, w = img_array.shape[:2]
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    # Calcola gradiente in x e y (direzione del tratto)
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)

    # Magnitudine e angolo del gradiente
    magnitudine = np.sqrt(gx**2 + gy**2)
    angolo = np.arctan2(gy, gx)

    # Normalizza magnitudine
    mag_norm = magnitudine / (magnitudine.max() + 1e-10)

    return gx, gy, mag_norm, angolo

def foglio_frecce(img_array, passo=18, soglia=0.08):
    # Foglio bianco con frecce che mostrano direzione del flusso
    h, w = img_array.shape[:2]
    gx, gy, mag, angolo = disegna_flusso(img_array)
    foglio = np.ones((h,w,3), dtype=np.uint8)*255

    for y in range(passo, h-passo, passo):
        for x in range(passo, w-passo, passo):
            m = mag[y,x]
            if m < soglia: continue

            # Direzione perpendicolare al gradiente = direzione del tratto
            ang = angolo[y,x] + np.pi/2
            lun = int(m * passo * 0.8)
            if lun < 2: continue

            dx = int(np.cos(ang)*lun)
            dy = int(np.sin(ang)*lun)

            # Intensita proporzionale alla magnitudine
            grigio = int(255 - m*220)
            colore = (grigio, grigio, grigio)

            # Disegna linea di flusso
            x1, y1 = x-dx//2, y-dy//2
            x2, y2 = x+dx//2, y+dy//2
            cv2.line(foglio,(x1,y1),(x2,y2),colore,1)

            # Punta della freccia
            cv2.circle(foglio,(x2,y2),1,(grigio//2,grigio//2,grigio//2),-1)

    return foglio

def foglio_streamlines(img_array, n_linee=80):
    # Linee di flusso continue che seguono il campo vettoriale
    h, w = img_array.shape[:2]
    gx, gy, mag, angolo = disegna_flusso(img_array)
    foglio = np.ones((h,w,3), dtype=np.uint8)*255

    np.random.seed(42)
    for _ in range(n_linee):
        # Punto di partenza casuale
        x = float(np.random.randint(10, w-10))
        y = float(np.random.randint(10, h-10))
        punti = []
        for step in range(60):
            ix, iy = int(x), int(y)
            if ix < 0 or ix >= w or iy < 0 or iy >= h: break
            m = mag[iy,ix]
            if m < 0.05: break
            punti.append((ix,iy))
            ang = angolo[iy,ix] + np.pi/2
            x += np.cos(ang)*1.5
            y += np.sin(ang)*1.5
        if len(punti) > 3:
            for i in range(1,len(punti)):
                t = i/len(punti)
                g = int(180 - t*150)
                cv2.line(foglio,punti[i-1],punti[i],(g,g,g),1)

    return foglio

def foglio_densita_flusso(img_array, passo=4):
    # Mappa di densita orientata — ogni pixel colorato
    # in base alla direzione locale del tratto
    h, w = img_array.shape[:2]
    gx, gy, mag, angolo = disegna_flusso(img_array)
    foglio = np.ones((h,w,3), dtype=np.uint8)*255

    # Converti angolo in grigio (0=nero, pi=bianco)
    ang_norm = (angolo + np.pi) / (2*np.pi)  # 0-1
    grigio = (ang_norm * 200 + 30).astype(np.uint8)

    # Applica solo dove c'e tratto
    mask = mag > 0.06
    foglio[:,:,0] = np.where(mask, grigio, 255).astype(np.uint8)
    foglio[:,:,1] = np.where(mask, grigio, 255).astype(np.uint8)
    foglio[:,:,2] = np.where(mask, grigio, 255).astype(np.uint8)

    return foglio

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    print("processo: " + nome)
    img = cv2.imread(percorso)
    h, w = img.shape[:2]

    f1 = foglio_frecce(img)
    f2 = foglio_streamlines(img)
    f3 = foglio_densita_flusso(img)

    # Salva fogli separati
    cv2.imwrite("flusso/"+nome+"_01_originale.jpg", img)
    cv2.imwrite("flusso/"+nome+"_02_frecce.jpg", f1)
    cv2.imwrite("flusso/"+nome+"_03_streamlines.jpg", f2)
    cv2.imwrite("flusso/"+nome+"_04_direzione.jpg", f3)

    # Tavola comparativa
    gap = 16
    comp = np.ones((h+40, w*4+gap*3, 3), dtype=np.uint8)*255
    comp[:h, :w] = img
    comp[:h, w+gap:w*2+gap] = f1
    comp[:h, w*2+gap*2:w*3+gap*2] = f2
    comp[:h, w*3+gap*3:] = f3

    f = cv2.FONT_HERSHEY_SIMPLEX
    for i, et in enumerate(["originale","frecce","streamlines","direzione"]):
        cv2.putText(comp, et, (i*(w+gap)+6, h+28),
            f, 0.45, (160,160,160), 1)

    cv2.imwrite("flusso/"+nome+"_comparativa.jpg", comp)
    print("  salvato in flusso/")

print("\nFatto! Apri flusso")
