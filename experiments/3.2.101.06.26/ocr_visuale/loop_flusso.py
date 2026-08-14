import cv2, numpy as np, os, glob

ITERAZIONI = 10
os.makedirs("loop_flusso", exist_ok=True)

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
    n = 0
    if hierarchy is not None:
        aree = [cv2.contourArea(c) for c in contours]
        max_area = max(aree) if aree else 1
        for idx, c in enumerate(contours):
            area = cv2.contourArea(c)
            if area < soglia_area: continue
            if hierarchy[0][idx][3] == -1:
                sp = max(1, int((area/max_area)*3))
                cv2.drawContours(nuova,[c],-1,(0,0,0),sp)
                n += 1
    return nuova, n

def analizza_flusso_blocchi(img_array):
    # restituisce immagine con direzione per blocchi
    # e dati numerici sul flusso
    h, w = img_array.shape[:2]
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    angolo = np.arctan2(sobely, sobelx)
    magnitudine = np.sqrt(sobelx**2 + sobely**2)
    magnitudine = cv2.normalize(
        magnitudine, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    # campo vettoriale
    campo = np.ones((h,w,3), dtype=np.uint8)*255
    block_size = max(16, min(w,h)//14)
    angoli_attivi = []

    for y in range(0, h-block_size, block_size):
        for x in range(0, w-block_size, block_size):
            zona_mag = magnitudine[y:y+block_size, x:x+block_size]
            if zona_mag.mean() < 8: continue
            zona_ang = angolo[y:y+block_size, x:x+block_size]
            ang_med = float(np.mean(zona_ang))
            angoli_attivi.append(ang_med)
            cx = x + block_size//2
            cy = y + block_size//2
            lung = block_size//2 - 2
            dx = int(np.cos(ang_med)*lung)
            dy = int(np.sin(ang_med)*lung)
            mag_norm = min(1, zona_mag.mean()/100)
            grigio = int(220 - mag_norm*180)
            cv2.line(campo,
                (cx-dx,cy-dy),(cx+dx,cy+dy),
                (grigio,grigio,grigio), 1
            )

    # metriche del flusso
    if angoli_attivi:
        # dispersione angolare: quanto sono variati gli angoli
        # 0 = tutti nella stessa direzione (flusso coerente)
        # alto = direzioni caotiche
        angoli_arr = np.array(angoli_attivi)
        # circolare std per angoli
        sin_mean = np.mean(np.sin(angoli_arr))
        cos_mean = np.mean(np.cos(angoli_arr))
        coerenza = np.sqrt(sin_mean**2 + cos_mean**2)  # 0-1
        direzione_dom = float(np.arctan2(sin_mean, cos_mean))
        n_vettori = len(angoli_attivi)
    else:
        coerenza = 0
        direzione_dom = 0
        n_vettori = 0

    return campo, {
        "coerenza": round(float(coerenza), 3),
        "direzione_dom_gradi": round(np.degrees(direzione_dom), 1),
        "n_vettori": n_vettori
    }

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    print("\n=== " + nome + " ===")
    cart = "loop_flusso/" + nome
    os.makedirs(cart, exist_ok=True)

    img = cv2.imread(percorso)
    h, w = img.shape[:2]
    soglie = [30,25,20,15,12,10,8,6,5,4,4,4,4,4,4]

    frames_orig = [img.copy()]
    frames_flusso = []
    metriche = []

    # analisi frame 0
    campo0, m0 = analizza_flusso_blocchi(img)
    frames_flusso.append(campo0.copy())
    metriche.append(m0)
    cv2.imwrite(cart+"/iter_00_orig.jpg", img)
    cv2.imwrite(cart+"/iter_00_flusso.jpg", campo0)
    print("  iter 0 — coerenza:"+str(m0["coerenza"])+
          " dir:"+str(m0["direzione_dom_gradi"])+"°")

    for it in range(1, ITERAZIONI+1):
        soglia = soglie[min(it-1,len(soglie)-1)]
        img, n_cont = estrai_contorni(img, soglia)
        campo, m = analizza_flusso_blocchi(img)
        frames_orig.append(img.copy())
        frames_flusso.append(campo.copy())
        metriche.append(m)
        cv2.imwrite(cart+"/iter_"+str(it).zfill(2)+"_orig.jpg", img)
        cv2.imwrite(cart+"/iter_"+str(it).zfill(2)+"_flusso.jpg", campo)
        print("  iter "+str(it)+" — coerenza:"+str(m["coerenza"])+
              " dir:"+str(m["direzione_dom_gradi"])+"° vettori:"+str(m["n_vettori"]))

    # --- sinottica doppia: sopra originale, sotto flusso ---
    sc = min(1.0, 130/h)
    tw, th = int(w*sc), int(h*sc)
    gap = 5
    n_frames = len(frames_orig)
    tot_w = (tw+gap)*n_frames
    sin = np.ones((th*2+gap+60, tot_w, 3), dtype=np.uint8)*255

    for idx in range(n_frames):
        xo = idx*(tw+gap)
        thumb_o = cv2.resize(frames_orig[idx],(tw,th))
        thumb_f = cv2.resize(frames_flusso[idx],(tw,th))
        sin[:th, xo:xo+tw] = thumb_o
        sin[th+gap:th*2+gap, xo:xo+tw] = thumb_f

        # etichetta
        label = "orig" if idx==0 else str(idx)
        cv2.putText(sin, label, (xo+2,th*2+gap+16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (160,160,160), 1)
        # coerenza
        coe = str(metriche[idx]["coerenza"])
        cv2.putText(sin, "c:"+coe, (xo+2,th*2+gap+30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.28, (120,120,120), 1)

    cv2.imwrite(cart+"/sinottica_doppia.jpg", sin)

    # --- grafico coerenza nel tempo ---
    gw, gh = 500, 140
    grafico = np.ones((gh+50, gw+60, 3), dtype=np.uint8)*255
    cv2.line(grafico,(40,gh+10),(gw+40,gh+10),(210,210,210),1)
    cv2.line(grafico,(40,10),(40,gh+10),(210,210,210),1)

    pts = []
    for i, m in enumerate(metriche):
        x = 40 + int((i/max(1,len(metriche)-1))*gw)
        y = 10 + int((1-m["coerenza"])*gh)
        pts.append((x,y))
    for i in range(1,len(pts)):
        cv2.line(grafico,pts[i-1],pts[i],(60,60,60),2)
    for pt in pts:
        cv2.circle(grafico,pt,3,(0,0,0),-1)

    # etichette asse y
    for val, label in [(0,"1.0"),(gh//2,"0.5"),(gh,"0.0")]:
        cv2.putText(grafico,label,(6,10+val),
            cv2.FONT_HERSHEY_SIMPLEX,0.3,(180,180,180),1)

    cv2.putText(grafico,"coerenza direzionale nel tempo",
        (40,gh+38),cv2.FONT_HERSHEY_SIMPLEX,0.4,(140,140,140),1)

    cv2.imwrite(cart+"/grafico_coerenza.jpg", grafico)

    # --- salva dati ---
    with open(cart+"/dati.txt","w") as f:
        f.write("immagine: "+nome+"\n\n")
        f.write("iter | coerenza | direzione_dom | n_vettori\n")
        f.write("-"*50+"\n")
        for i, m in enumerate(metriche):
            f.write(str(i).zfill(2)+" | "+
                str(m["coerenza"])+" | "+
                str(m["direzione_dom_gradi"])+"° | "+
                str(m["n_vettori"])+"\n")

print("\nFatto! Apri loop_flusso")
