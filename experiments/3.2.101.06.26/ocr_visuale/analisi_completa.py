import cv2, numpy as np, os, glob
import pytesseract
from pytesseract import Output

os.makedirs("analisi_completa", exist_ok=True)

immagini = []
for fmt in ["*.jpg","*.jpeg","*.png"]:
    immagini += glob.glob(fmt)

# ============================================================
# FUNZIONI BASE
# ============================================================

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

def misura_complessita(img_array):
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    # 1. entropia visiva
    hist = cv2.calcHist([gray],[0],None,[256],[0,256])
    hist_norm = hist / hist.sum()
    entropia = float(-np.sum(
        hist_norm[hist_norm>0] * np.log2(hist_norm[hist_norm>0])
    ))
    # 2. densita segno
    _, binary = cv2.threshold(gray,128,255,cv2.THRESH_BINARY_INV)
    densita = float(np.sum(binary>0)) / (binary.shape[0]*binary.shape[1])
    # 3. varianza locale (texture)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    varianza = float(laplacian.var())
    # indice complessita combinato (0-1)
    e_norm = min(1, entropia/8)
    d_norm = min(1, densita*5)
    v_norm = min(1, varianza/500)
    complessita = round((e_norm+d_norm+v_norm)/3, 3)
    return complessita, {
        "entropia": round(entropia,3),
        "densita": round(densita,4),
        "varianza": round(varianza,1),
        "complessita": complessita
    }

def misura_ocr_conf(img_array):
    try:
        dati = pytesseract.image_to_data(
            img_array, lang="ita+eng",
            output_type=Output.DICT,
            config="--psm 3"
        )
        confs = [int(c) for c in dati["conf"] if int(c) > 0]
        return round(float(np.mean(confs)),1) if confs else 0.0
    except:
        return 0.0

def misura_flusso(img_array):
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    angolo = np.arctan2(sobely, sobelx)
    magnitudine = np.sqrt(sobelx**2 + sobely**2)
    mag_norm = cv2.normalize(
        magnitudine, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)
    mask = mag_norm > 20
    if not mask.any():
        return 0.0, 0.0
    angoli = angolo[mask]
    sin_m = np.mean(np.sin(angoli))
    cos_m = np.mean(np.cos(angoli))
    coerenza = float(np.sqrt(sin_m**2+cos_m**2))
    dir_dom = float(np.degrees(np.arctan2(sin_m,cos_m)))
    return round(coerenza,3), round(dir_dom,1)

def misura_fourier(img_array):
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    magnitudine = np.abs(fshift)
    log_mag = np.log1p(magnitudine)
    h2, w2 = log_mag.shape
    cy, cx = h2//2, w2//2
    striscia_h = log_mag[cy-3:cy+3,:]
    striscia_v = log_mag[:,cx-3:cx+3]
    eh = float(np.sum(striscia_h))
    ev = float(np.sum(striscia_v))
    tot = eh+ev
    ratio_hv = round(eh/tot,3) if tot>0 else 0.5
    max_r = min(cy,cx)
    er = []
    for r in range(5,max_r,5):
        mask = np.zeros_like(log_mag)
        cv2.circle(mask,(cx,cy),r,1,2)
        er.append(float(np.sum(log_mag*mask)))
    if er:
        er = np.array(er)
        simm = round(float(1-np.std(er)/max(np.mean(er),1)),3)
        simm = max(0,min(1,simm))
    else:
        simm = 0
    return ratio_hv, simm

def render_flusso_campo(img_array, tw, th):
    img_r = cv2.resize(img_array,(tw,th))
    gray = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    angolo = np.arctan2(sobely, sobelx)
    magnitudine = np.sqrt(sobelx**2+sobely**2)
    magnitudine = cv2.normalize(
        magnitudine,None,0,255,cv2.NORM_MINMAX
    ).astype(np.uint8)
    campo = np.ones((th,tw,3),dtype=np.uint8)*255
    step = max(10, min(tw,th)//16)
    for y in range(step,th-step,step):
        for x in range(step,tw-step,step):
            zm = magnitudine[
                max(0,y-step//2):y+step//2,
                max(0,x-step//2):x+step//2
            ]
            if zm.mean()<12: continue
            za = angolo[
                max(0,y-step//2):y+step//2,
                max(0,x-step//2):x+step//2
            ]
            am = float(np.mean(za))
            lung = int(step*0.4)
            if lung<2: continue
            dx=int(np.cos(am)*lung)
            dy=int(np.sin(am)*lung)
            intensita=max(40,int(255-zm.mean()*1.5))
            cv2.arrowedLine(campo,(x,y),(x+dx,y+dy),
                (intensita,intensita,intensita),1,tipLength=0.35)
    return campo

def render_spettro(img_array, tw, th):
    img_r = cv2.resize(img_array,(tw,th))
    gray = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    log_mag = np.log1p(np.abs(fshift))
    log_norm = cv2.normalize(
        log_mag,None,0,255,cv2.NORM_MINMAX
    ).astype(np.uint8)
    return cv2.cvtColor(255-log_norm, cv2.COLOR_GRAY2BGR)

def disegna_curva(valori, label, w, h, colore=(60,60,60)):
    g = np.ones((h,w,3),dtype=np.uint8)*255
    cv2.line(g,(20,h-15),(w-8,h-15),(210,210,210),1)
    cv2.line(g,(20,8),(20,h-15),(210,210,210),1)
    n = len(valori)
    if n < 2: return g
    vmin,vmax = min(valori),max(valori)
    rng = vmax-vmin if vmax!=vmin else 1
    pts = []
    for i,v in enumerate(valori):
        x = 20+int((i/max(1,n-1))*(w-28))
        y = 8+int((1-(v-vmin)/rng)*(h-25))
        pts.append((x,y))
    for i in range(1,len(pts)):
        cv2.line(g,pts[i-1],pts[i],colore,1)
    for pt in pts:
        cv2.circle(g,pt,2,colore,-1)
    cv2.putText(g,label,(22,h-4),
        cv2.FONT_HERSHEY_SIMPLEX,0.28,(160,160,160),1)
    return g

# ============================================================
# ANALISI PRINCIPALE
# ============================================================

ITERAZIONI = 10
soglie = [30,25,20,15,12,10,8,6,5,4,4,4,4,4,4]

# raccoglie dati globali per grafico correlazione finale
dati_globali = []

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    print("\n=== "+nome+" ===")
    cart = "analisi_completa/"+nome
    os.makedirs(cart, exist_ok=True)

    img_orig = cv2.imread(percorso)
    h, w = img_orig.shape[:2]

    # complessita immagine originale
    comp_idx, comp_dati = misura_complessita(img_orig)
    print("  complessita: "+str(comp_idx))

    img = img_orig.copy()
    frames = [img.copy()]

    # metriche per ogni iterazione
    vals_ocr = [misura_ocr_conf(img)]
    vals_coe = [misura_flusso(img)[0]]
    vals_hv  = [misura_fourier(img)[0]]
    vals_simm= [misura_fourier(img)[1]]

    punto_dissoluzione = None
    soglie_iter = [30,25,20,15,12,10,8,6,5,4,4,4,4,4,4]

    for it in range(1, ITERAZIONI+1):
        soglia = soglie_iter[min(it-1,len(soglie_iter)-1)]
        img = estrai_contorni(img, soglia)
        frames.append(img.copy())
        ocr_c = misura_ocr_conf(img)
        coe,_ = misura_flusso(img)
        hv,simm = misura_fourier(img)
        vals_ocr.append(ocr_c)
        vals_coe.append(coe)
        vals_hv.append(hv)
        vals_simm.append(simm)
        if punto_dissoluzione is None and ocr_c < 10:
            punto_dissoluzione = it
        print("  iter "+str(it)+
              " ocr:"+str(ocr_c)+
              " coe:"+str(coe)+
              " hv:"+str(hv))

    dati_globali.append({
        "nome": nome,
        "complessita": comp_idx,
        "dissoluzione": punto_dissoluzione or ITERAZIONI+1,
        "ocr_0": vals_ocr[0],
        "coe_0": vals_coe[0],
        "hv_0": vals_hv[0]
    })

    # --------------------------------------------------------
    # TAVOLA SINOTTICA TRIPLA
    # ogni colonna = iterazione
    # riga 1 = forma (contorni)
    # riga 2 = gesto (flusso)
    # riga 3 = frequenza (fourier)
    # --------------------------------------------------------
    sc = min(1.0, 100/h)
    tw, th = int(w*sc), int(h*sc)
    gap = 4
    n_f = len(frames)
    tot_w = (tw+gap)*n_f
    row_h = th+gap
    sin = np.ones((row_h*3+50, tot_w, 3), dtype=np.uint8)*255

    for idx, fr in enumerate(frames):
        xo = idx*(tw+gap)
        # riga 1: forma
        sin[:th, xo:xo+tw] = cv2.resize(fr,(tw,th))
        # riga 2: flusso
        campo = render_flusso_campo(fr, tw, th)
        sin[row_h:row_h+th, xo:xo+tw] = campo
        # riga 3: spettro
        spettro = render_spettro(fr, tw, th)
        sin[row_h*2:row_h*2+th, xo:xo+tw] = spettro
        # etichetta
        label = "orig" if idx==0 else str(idx)
        cv2.putText(sin,label,(xo+2,row_h*3+14),
            cv2.FONT_HERSHEY_SIMPLEX,0.28,(160,160,160),1)
        # marca punto dissoluzione
        if idx == punto_dissoluzione:
            cv2.rectangle(sin,(xo,0),(xo+tw,row_h*3),(180,40,40),1)
            cv2.putText(sin,"D",(xo+tw//2-4,row_h*3+28),
                cv2.FONT_HERSHEY_SIMPLEX,0.3,(180,40,40),1)

    # etichette righe
    cv2.putText(sin,"forma",  (2,th//2),
        cv2.FONT_HERSHEY_SIMPLEX,0.3,(180,180,180),1)
    cv2.putText(sin,"gesto",  (2,row_h+th//2),
        cv2.FONT_HERSHEY_SIMPLEX,0.3,(180,180,180),1)
    cv2.putText(sin,"ritmo",  (2,row_h*2+th//2),
        cv2.FONT_HERSHEY_SIMPLEX,0.3,(180,180,180),1)

    cv2.imwrite(cart+"/sinottica_tripla.jpg", sin)

    # --------------------------------------------------------
    # GRAFICI METRICHE
    # --------------------------------------------------------
    gw2 = max(300, w//2)
    gh2 = 80
    g_ocr  = disegna_curva(vals_ocr,  "confidenza OCR",    gw2,gh2)
    g_coe  = disegna_curva(vals_coe,  "coerenza flusso",   gw2,gh2)
    g_hv   = disegna_curva(vals_hv,   "ratio H/V fourier", gw2,gh2)
    g_simm = disegna_curva(vals_simm, "simmetria fourier", gw2,gh2)

    gap3 = 8
    grafici = np.ones((gh2*2+gap3+10, gw2*2+gap3, 3),dtype=np.uint8)*255
    grafici[:gh2, :gw2] = g_ocr
    grafici[:gh2, gw2+gap3:] = g_coe
    grafici[gh2+gap3:gh2*2+gap3, :gw2] = g_hv
    grafici[gh2+gap3:gh2*2+gap3, gw2+gap3:] = g_simm

    cv2.imwrite(cart+"/grafici_metriche.jpg", grafici)

    # --------------------------------------------------------
    # SALVA DATI
    # --------------------------------------------------------
    with open(cart+"/dati.txt","w") as f:
        f.write("immagine: "+nome+"\n")
        f.write("complessita visiva: "+str(comp_idx)+"\n")
        f.write("  entropia: "+str(comp_dati["entropia"])+"\n")
        f.write("  densita: "+str(comp_dati["densita"])+"\n")
        f.write("  varianza: "+str(comp_dati["varianza"])+"\n")
        f.write("punto dissoluzione: "+
            (str(punto_dissoluzione) if punto_dissoluzione
            else "non dissolto")+"\n\n")
        f.write("iter | ocr  | coerenza | ratio_hv | simmetria\n")
        f.write("-"*55+"\n")
        for i in range(len(vals_ocr)):
            f.write(str(i).zfill(2)+" | "+
                str(vals_ocr[i])+" | "+
                str(vals_coe[i])+" | "+
                str(vals_hv[i])+" | "+
                str(vals_simm[i])+"\n")

    print("  sinottica: "+cart+"/sinottica_tripla.jpg")

# ============================================================
# GRAFICO CORRELAZIONE GLOBALE
# complessita visiva vs punto di dissoluzione
# ============================================================
if len(dati_globali) >= 2:
    gw3, gh3 = 500, 400
    corr = np.ones((gh3+80, gw3+80, 3), dtype=np.uint8)*255

    # assi
    cv2.line(corr,(60,gh3+20),(gw3+60,gh3+20),(180,180,180),1)
    cv2.line(corr,(60,20),(60,gh3+20),(180,180,180),1)

    comps = [d["complessita"] for d in dati_globali]
    diss  = [d["dissoluzione"] for d in dati_globali]
    cmin,cmax = min(comps),max(comps)
    dmin,dmax = min(diss),max(diss)
    crng = cmax-cmin if cmax!=cmin else 1
    drng = dmax-dmin if dmax!=dmin else 1

    punti = []
    for d in dati_globali:
        px = 60+int((d["complessita"]-cmin)/crng*(gw3-20))
        py = 20+int((1-(d["dissoluzione"]-dmin)/drng)*(gh3-20))
        punti.append((px,py))
        cv2.circle(corr,(px,py),5,(40,40,40),-1)
        cv2.putText(corr, d["nome"][:10],(px+7,py+4),
            cv2.FONT_HERSHEY_SIMPLEX,0.28,(140,140,140),1)

    # linea di tendenza se abbastanza punti
    if len(punti) >= 3:
        pts_arr = np.array(punti)
        x_arr = pts_arr[:,0].astype(np.float32)
        y_arr = pts_arr[:,1].astype(np.float32)
        z = np.polyfit(x_arr, y_arr, 1)
        p = np.poly1d(z)
        x0,x1 = int(x_arr.min()),int(x_arr.max())
        y0,y1 = int(p(x0)),int(p(x1))
        cv2.line(corr,(x0,y0),(x1,y1),(180,180,180),1)

    cv2.putText(corr,"complessita visiva →",
        (60,gh3+50),cv2.FONT_HERSHEY_SIMPLEX,0.4,(140,140,140),1)
    cv2.putText(corr,"resistenza dissoluzione",
        (4,gh3//2),cv2.FONT_HERSHEY_SIMPLEX,0.35,(140,140,140),1)
    cv2.putText(corr,"complessita vs dissoluzione",
        (60,gh3+70),cv2.FONT_HERSHEY_SIMPLEX,0.45,(100,100,100),1)

    cv2.imwrite("analisi_completa/correlazione_globale.jpg", corr)
    print("\nGrafico correlazione: analisi_completa/correlazione_globale.jpg")

    # salva tabella globale
    with open("analisi_completa/tabella_globale.txt","w") as f:
        f.write("nome | complessita | dissoluzione | ocr_0 | coe_0 | hv_0\n")
        f.write("-"*70+"\n")
        for d in dati_globali:
            f.write(d["nome"]+" | "+
                str(d["complessita"])+" | "+
                str(d["dissoluzione"])+" | "+
                str(d["ocr_0"])+" | "+
                str(d["coe_0"])+" | "+
                str(d["hv_0"])+"\n")

print("\nFatto! Apri analisi_completa")
