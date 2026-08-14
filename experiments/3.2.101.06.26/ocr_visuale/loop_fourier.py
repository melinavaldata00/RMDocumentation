import cv2, numpy as np, os, glob

ITERAZIONI = 10
os.makedirs("loop_fourier", exist_ok=True)

immagini = []
for fmt in ["*.jpg","*.jpeg","*.png"]:
    immagini += glob.glob(fmt)

def estrai_contorni(img_array, soglia_area=15):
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
    nuova = np.ones((h,w,3), dtype=np.uint8)*255
    if hierarchy is not None:
        aree = [cv2.contourArea(c) for c in contours]
        max_area = max(aree) if aree else 1
        for idx, c in enumerate(contours):
            area = cv2.contourArea(c)
            if area < soglia_area: continue
            if hierarchy[0][idx][3] == -1:
                sp = max(1, int((area/max_area)*3))
                cv2.drawContours(nuova,[c],-1,(0,0,0),sp)
    return nuova

def spettro_fourier(img_array):
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    magnitudine = np.abs(fshift)
    log_mag = np.log1p(magnitudine)
    log_norm = cv2.normalize(
        log_mag, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)
    # sfondo bianco
    spettro = 255 - log_norm
    spettro = cv2.cvtColor(spettro, cv2.COLOR_GRAY2BGR)

    # metriche
    h2, w2 = log_mag.shape
    cy, cx = h2//2, w2//2
    # energia orizzontale vs verticale
    striscia_h = log_mag[cy-2:cy+2, :]
    striscia_v = log_mag[:, cx-2:cx+2]
    energia_h = float(np.sum(striscia_h))
    energia_v = float(np.sum(striscia_v))
    tot = energia_h + energia_v
    ratio_hv = round(energia_h/tot, 3) if tot > 0 else 0.5

    # simmetria radiale: quanto e circolare lo spettro
    # testo = asimmetrico, rumore = simmetrico
    max_r = min(cy, cx) - 1
    energie_r = []
    for r in range(1, max_r, 2):
        mask = np.zeros_like(log_mag)
        cv2.circle(mask,(cx,cy),r,1,1)
        energie_r.append(float(np.sum(log_mag*mask)))
    if energie_r:
        er = np.array(energie_r)
        er_norm = er/er.max() if er.max()>0 else er
        entropia = float(-np.sum(
            er_norm[er_norm>0]*np.log(er_norm[er_norm>0]+1e-10)
        ))
    else:
        entropia = 0

    return spettro, {
        "ratio_hv": ratio_hv,
        "entropia": round(entropia, 2)
    }

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    print("\n=== " + nome + " ===")
    cart = "loop_fourier/" + nome
    os.makedirs(cart, exist_ok=True)

    img = cv2.imread(percorso)
    h, w = img.shape[:2]
    soglie = [30,25,20,15,12,10,8,6,5,4,4,4,4,4,4]

    frames_orig = [img.copy()]
    frames_spettro = []
    metriche = []

    sp0, m0 = spettro_fourier(img)
    frames_spettro.append(sp0)
    metriche.append(m0)
    cv2.imwrite(cart+"/iter_00_orig.jpg", img)
    cv2.imwrite(cart+"/iter_00_spettro.jpg", sp0)
    print("  iter 0 — ratio_hv:"+str(m0["ratio_hv"])+
          " entropia:"+str(m0["entropia"]))

    for it in range(1, ITERAZIONI+1):
        soglia = soglie[min(it-1,len(soglie)-1)]
        img = estrai_contorni(img, soglia)
        sp, m = spettro_fourier(img)
        frames_orig.append(img.copy())
        frames_spettro.append(sp)
        metriche.append(m)
        cv2.imwrite(cart+"/iter_"+str(it).zfill(2)+"_orig.jpg", img)
        cv2.imwrite(cart+"/iter_"+str(it).zfill(2)+"_spettro.jpg", sp)
        print("  iter "+str(it)+" — ratio_hv:"+str(m["ratio_hv"])+
              " entropia:"+str(m["entropia"]))

    # --- sinottica doppia ---
    sc = min(1.0, 120/h)
    tw, th = int(w*sc), int(h*sc)
    gap = 5
    n = len(frames_orig)
    tot_w = (tw+gap)*n
    sin = np.ones((th*2+gap+50, tot_w, 3), dtype=np.uint8)*255

    for idx in range(n):
        xo = idx*(tw+gap)
        sin[:th, xo:xo+tw] = cv2.resize(frames_orig[idx],(tw,th))
        sin[th+gap:th*2+gap, xo:xo+tw] = cv2.resize(
            frames_spettro[idx],(tw,th)
        )
        label = "orig" if idx==0 else str(idx)
        cv2.putText(sin,label,(xo+2,th*2+gap+14),
            cv2.FONT_HERSHEY_SIMPLEX,0.28,(160,160,160),1)
        cv2.putText(sin,str(metriche[idx]["ratio_hv"]),
            (xo+2,th*2+gap+26),
            cv2.FONT_HERSHEY_SIMPLEX,0.25,(120,120,120),1)

    cv2.imwrite(cart+"/sinottica_doppia.jpg", sin)

    # --- grafico doppio: ratio_hv e entropia ---
    gw, gh = 500, 100
    pad = 40
    grafico = np.ones((gh*2+pad*3, gw+60, 3), dtype=np.uint8)*255

    for g_idx, (chiave, etichetta, colore) in enumerate([
        ("ratio_hv", "bilanciamento H/V (0.5=neutro)", (60,60,60)),
        ("entropia", "entropia spettrale", (120,120,120))
    ]):
        y_off = pad + g_idx*(gh+pad)
        cv2.line(grafico,(40,y_off+gh),(gw+40,y_off+gh),(210,210,210),1)
        cv2.line(grafico,(40,y_off),(40,y_off+gh),(210,210,210),1)

        valori = [m[chiave] for m in metriche]
        vmin, vmax = min(valori), max(valori)
        rng = vmax-vmin if vmax>vmin else 1

        pts = []
        for i,v in enumerate(valori):
            x = 40+int((i/max(1,len(valori)-1))*gw)
            y = y_off+int((1-(v-vmin)/rng)*gh)
            pts.append((x,y))
        for i in range(1,len(pts)):
            cv2.line(grafico,pts[i-1],pts[i],colore,2)
        for pt in pts:
            cv2.circle(grafico,pt,3,(0,0,0),-1)

        # linea neutra per ratio_hv
        if chiave=="ratio_hv":
            y_neutro = y_off+int((1-(0.5-vmin)/rng)*gh)
            cv2.line(grafico,(40,y_neutro),(gw+40,y_neutro),
                (200,200,200),1)

        cv2.putText(grafico,etichetta,(42,y_off+gh+14),
            cv2.FONT_HERSHEY_SIMPLEX,0.35,(140,140,140),1)

    cv2.imwrite(cart+"/grafici.jpg", grafico)

    with open(cart+"/dati.txt","w") as f:
        f.write("immagine: "+nome+"\n\n")
        f.write("iter | ratio_hv | entropia\n")
        f.write("-"*35+"\n")
        for i,m in enumerate(metriche):
            f.write(str(i).zfill(2)+" | "+
                str(m["ratio_hv"])+" | "+
                str(m["entropia"])+"\n")

print("\nFatto! Apri loop_fourier")
