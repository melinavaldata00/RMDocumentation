import cv2, numpy as np, os, glob

ITERAZIONI = 10
os.makedirs("loop_contorni", exist_ok=True)

immagini = []
for fmt in ["*.jpg","*.jpeg","*.png"]:
    immagini += glob.glob(fmt)

def estrai_e_ridisegna(img_array, soglia_area=20):
    h, w = img_array.shape[:2]

    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3,3), 0)
    binary = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 4
    )

    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )

    # Ridisegna solo i contorni esterni su foglio bianco
    nuova = np.ones((h,w,3), dtype=np.uint8) * 255
    n_contorni = 0

    if hierarchy is not None:
        aree = [cv2.contourArea(c) for c in contours]
        max_area = max(aree) if aree else 1
        for idx, c in enumerate(contours):
            area = cv2.contourArea(c)
            if area < soglia_area: continue
            if hierarchy[0][idx][3] == -1:
                spessore = max(1, int((area/max_area)*3))
                cv2.drawContours(nuova, [c], -1, (0,0,0), spessore)
                n_contorni += 1

    return nuova, n_contorni

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    print("\n=== " + nome + " ===")
    cart = "loop_contorni/" + nome
    os.makedirs(cart, exist_ok=True)

    img = cv2.imread(percorso)
    h, w = img.shape[:2]
    cv2.imwrite(cart+"/iter_00.jpg", img)
    frames = [img.copy()]
    n_contorni_per_iter = []

    # soglia area decresce ad ogni iterazione
    # all'inizio filtra molto rumore, poi diventa piu permissiva
    # per seguire la degenerazione della forma
    soglie = [30, 25, 20, 15, 12, 10, 8, 6, 5, 4]

    for it in range(1, ITERAZIONI+1):
        soglia = soglie[min(it-1, len(soglie)-1)]
        img, n = estrai_e_ridisegna(img, soglia)
        n_contorni_per_iter.append(n)
        frames.append(img.copy())
        cv2.imwrite(cart+"/iter_"+str(it).zfill(2)+".jpg", img)
        print("  iter "+str(it)+" — "+str(n)+" contorni")

    # --- tavola sinottica orizzontale ---
    sc = min(1.0, 160/h)
    tw, th = int(w*sc), int(h*sc)
    gap = 6
    tot_w = (tw+gap)*len(frames)
    sin = np.ones((th+50, tot_w, 3), dtype=np.uint8)*255

    for idx, fr in enumerate(frames):
        thumb = cv2.resize(fr, (tw,th))
        xo = idx*(tw+gap)
        sin[:th, xo:xo+tw] = thumb
        # numero iterazione
        label = "orig" if idx==0 else str(idx)
        cv2.putText(sin, label, (xo+2, th+16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180,180,180), 1)
        # numero contorni
        if idx > 0:
            cv2.putText(sin, str(n_contorni_per_iter[idx-1])+"c",
                (xo+2, th+30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200,200,200), 1)

    cv2.imwrite(cart+"/sinottica.jpg", sin)

    # --- tavola 2x5 grid ---
    cols = 5
    rows = (len(frames)+cols-1)//cols
    sc2 = min(1.0, 200/h)
    gw, gh = int(w*sc2), int(h*sc2)
    grid_gap = 10
    grid = np.ones(
        (rows*(gh+grid_gap)+grid_gap, cols*(gw+grid_gap)+grid_gap, 3),
        dtype=np.uint8
    )*245

    for idx, fr in enumerate(frames):
        row = idx//cols
        col = idx%cols
        thumb = cv2.resize(fr,(gw,gh))
        y0 = grid_gap + row*(gh+grid_gap)
        x0 = grid_gap + col*(gw+grid_gap)
        grid[y0:y0+gh, x0:x0+gw] = thumb
        label = "originale" if idx==0 else "iter "+str(idx)
        cv2.putText(grid, label, (x0+4, y0+gh-6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (180,180,180), 1)

    cv2.imwrite(cart+"/grid.jpg", grid)

    # --- grafico degenerazione ---
    # mostra come il numero di contorni cambia nel tempo
    gw2, gh2 = 400, 120
    grafico = np.ones((gh2+40, gw2+40, 3), dtype=np.uint8)*255
    if n_contorni_per_iter:
        max_n = max(n_contorni_per_iter) or 1
        pts = []
        for idx, n in enumerate(n_contorni_per_iter):
            x = 20 + int((idx/max(1,len(n_contorni_per_iter)-1))*gw2)
            y = 20 + int((1 - n/max_n)*(gh2-20))
            pts.append((x,y))
        for i in range(1,len(pts)):
            cv2.line(grafico, pts[i-1], pts[i], (80,80,80), 1)
        for pt in pts:
            cv2.circle(grafico, pt, 3, (0,0,0), -1)
        cv2.putText(grafico, "contorni per iterazione",
            (20, gh2+30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160,160,160), 1)

    cv2.imwrite(cart+"/degenerazione.jpg", grafico)

    # --- salva dati numerici ---
    with open(cart+"/dati.txt","w") as f:
        f.write("immagine: "+nome+"\n")
        f.write("iterazioni: "+str(ITERAZIONI)+"\n\n")
        for i, n in enumerate(n_contorni_per_iter):
            f.write("iter "+str(i+1)+": "+str(n)+" contorni\n")

    print("  sinottica: "+cart+"/sinottica.jpg")
    print("  grid:      "+cart+"/grid.jpg")

print("\nFatto! Apri loop_contorni")
