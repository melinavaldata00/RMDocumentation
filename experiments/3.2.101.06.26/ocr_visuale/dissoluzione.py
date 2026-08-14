import cv2, numpy as np, os, glob
import pytesseract
from pytesseract import Output

ITERAZIONI = 15
os.makedirs("dissoluzione", exist_ok=True)

immagini = []
for fmt in ["*.jpg","*.jpeg","*.png"]:
    immagini += glob.glob(fmt)

def estrai_contorni(img_array, soglia_area):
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

def misura_testualita(img_array):
    # Tre metriche combinate che misurano quanto l'immagine
    # assomiglia ancora a scrittura

    # 1. confidenza OCR media
    try:
        dati = pytesseract.image_to_data(
            img_array, lang="ita+eng",
            output_type=Output.DICT,
            config="--psm 3"
        )
        confs = [int(c) for c in dati["conf"] if int(c) > 0]
        conf_media = np.mean(confs) if confs else 0
        n_parole = len([t for t in dati["text"] if t.strip()])
    except:
        conf_media = 0
        n_parole = 0

    # 2. densita pixel scuri (quanto testo c'e ancora)
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV)
    densita = np.sum(binary > 0) / (binary.shape[0]*binary.shape[1]) * 100

    # 3. regolarita delle righe orizzontali
    # testo reale ha proiezione orizzontale con picchi regolari
    proiezione = np.sum(binary, axis=1)
    if proiezione.max() > 0:
        proiezione_norm = proiezione / proiezione.max()
        # varianza della proiezione = quanto e strutturato in righe
        varianza = float(np.var(proiezione_norm))
    else:
        varianza = 0

    return {
        "conf_ocr": round(conf_media, 1),
        "n_parole": n_parole,
        "densita_px": round(densita, 2),
        "varianza_righe": round(varianza, 4)
    }

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    print("\n=== " + nome + " ===")
    cart = "dissoluzione/" + nome
    os.makedirs(cart, exist_ok=True)

    img = cv2.imread(percorso)
    h, w = img.shape[:2]

    frames = [img.copy()]
    metriche = []
    soglie = [30,25,20,15,12,10,8,6,5,4,4,4,4,4,4]

    # misura iter 0 (originale)
    m0 = misura_testualita(img)
    metriche.append(m0)
    cv2.imwrite(cart+"/iter_00.jpg", img)
    print("  iter 0 — conf:"+str(m0["conf_ocr"])+"% parole:"+str(m0["n_parole"]))

    # punto di dissoluzione = quando conf scende sotto 10%
    punto_dissoluzione = None

    for it in range(1, ITERAZIONI+1):
        soglia = soglie[min(it-1, len(soglie)-1)]
        img, n_cont = estrai_contorni(img, soglia)
        m = misura_testualita(img)
        metriche.append(m)
        frames.append(img.copy())
        cv2.imwrite(cart+"/iter_"+str(it).zfill(2)+".jpg", img)

        if punto_dissoluzione is None and m["conf_ocr"] < 10:
            punto_dissoluzione = it

        print("  iter "+str(it)+" — conf:"+str(m["conf_ocr"])+
              "% parole:"+str(m["n_parole"])+
              " densita:"+str(m["densita_px"])+"%")

    if punto_dissoluzione:
        print("  DISSOLUZIONE alla iterazione "+str(punto_dissoluzione))
    else:
        print("  testo ancora parzialmente riconoscibile dopo "+str(ITERAZIONI)+" iterazioni")

    # --- tavola sinottica con metriche ---
    sc = min(1.0, 140/h)
    tw, th = int(w*sc), int(h*sc)
    gap = 6
    tot_w = (tw+gap)*len(frames)
    sin = np.ones((th+60, tot_w, 3), dtype=np.uint8)*255

    for idx, fr in enumerate(frames):
        thumb = cv2.resize(fr,(tw,th))
        xo = idx*(tw+gap)
        sin[:th, xo:xo+tw] = thumb

        # linea rossa al punto di dissoluzione
        if idx == punto_dissoluzione:
            cv2.rectangle(sin,(xo,0),(xo+tw,th),(200,50,50),2)

        conf = metriche[idx]["conf_ocr"]
        label = "orig" if idx==0 else str(idx)
        cv2.putText(sin, label, (xo+2,th+14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (160,160,160), 1)
        cv2.putText(sin, str(conf)+"%", (xo+2,th+28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100,100,100), 1)

    if punto_dissoluzione:
        xd = punto_dissoluzione*(tw+gap)
        cv2.putText(sin, "dissoluzione", (xd+2,th+44),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200,50,50), 1)

    cv2.imwrite(cart+"/sinottica.jpg", sin)

    # --- grafico dissoluzione ---
    gw, gh = 500, 160
    grafico = np.ones((gh+60, gw+60, 3), dtype=np.uint8)*255
    n_pts = len(metriche)

    # asse
    cv2.line(grafico,(40,gh+10),(gw+40,gh+10),(200,200,200),1)
    cv2.line(grafico,(40,10),(40,gh+10),(200,200,200),1)

    # linea confidenza OCR
    pts_conf = []
    for i, m in enumerate(metriche):
        x = 40 + int((i/max(1,n_pts-1))*gw)
        y = 10 + int((1 - m["conf_ocr"]/100)*(gh))
        pts_conf.append((x,y))
    for i in range(1,len(pts_conf)):
        cv2.line(grafico,pts_conf[i-1],pts_conf[i],(50,50,50),2)
    for pt in pts_conf:
        cv2.circle(grafico,pt,3,(0,0,0),-1)

    # linea soglia dissoluzione (10%)
    y_soglia = 10 + int((1-0.10)*gh)
    cv2.line(grafico,(40,y_soglia),(gw+40,y_soglia),(200,100,100),1)
    cv2.putText(grafico,"10%",(gw+42,y_soglia+4),
        cv2.FONT_HERSHEY_SIMPLEX,0.3,(200,100,100),1)

    # punto dissoluzione
    if punto_dissoluzione and punto_dissoluzione < len(pts_conf):
        pd_pt = pts_conf[punto_dissoluzione]
        cv2.circle(grafico,pd_pt,6,(180,40,40),-1)
        cv2.putText(grafico,"iter "+str(punto_dissoluzione),
            (pd_pt[0]+6,pd_pt[1]),
            cv2.FONT_HERSHEY_SIMPLEX,0.35,(180,40,40),1)

    cv2.putText(grafico,"confidenza OCR nel tempo",
        (40,gh+40),cv2.FONT_HERSHEY_SIMPLEX,0.4,(140,140,140),1)

    cv2.imwrite(cart+"/grafico_dissoluzione.jpg", grafico)

    # --- salva dati ---
    with open(cart+"/dati.txt","w") as f:
        f.write("immagine: "+nome+"\n")
        f.write("punto dissoluzione: iter "+
            str(punto_dissoluzione)+" \n\n" if punto_dissoluzione
            else "non dissolto in "+str(ITERAZIONI)+" iter\n\n")
        f.write("iter | conf_ocr | n_parole | densita_px | varianza_righe\n")
        f.write("-"*60+"\n")
        for i, m in enumerate(metriche):
            f.write(str(i).zfill(2)+" | "+
                str(m["conf_ocr"])+" | "+
                str(m["n_parole"])+" | "+
                str(m["densita_px"])+" | "+
                str(m["varianza_righe"])+"\n")

print("\nFatto! Apri dissoluzione")
