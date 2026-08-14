import cv2, numpy as np, os, glob

os.makedirs("fourier", exist_ok=True)

immagini = []
for fmt in ["*.jpg","*.jpeg","*.png"]:
    immagini += glob.glob(fmt)

def analizza_fourier(img_array):
    h, w = img_array.shape[:2]
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

    # --- trasformata di Fourier ---
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)  # sposta il centro a (0,0)
    magnitudine = np.abs(fshift)
    log_mag = np.log1p(magnitudine)

    # normalizza per visualizzazione
    log_norm = cv2.normalize(
        log_mag, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    # --- tavola 1: spettro grezzo in b/n ---
    spettro_bn = cv2.applyColorMap(log_norm, cv2.COLORMAP_BONE)
    # inverti: sfondo bianco, frequenze scure
    spettro_bn = 255 - cv2.cvtColor(
        cv2.cvtColor(log_norm, cv2.COLOR_GRAY2BGR),
        cv2.COLOR_BGR2GRAY
    )
    spettro_bn = cv2.cvtColor(spettro_bn, cv2.COLOR_GRAY2BGR)

    # --- tavola 2: spettro con soglia ---
    # mostra solo le frequenze dominanti
    soglia = np.percentile(log_mag, 97)
    dominanti = np.zeros_like(log_norm)
    dominanti[log_mag > soglia] = 255
    spettro_dominanti = cv2.cvtColor(dominanti, cv2.COLOR_GRAY2BGR)
    # inverti per sfondo bianco
    spettro_dominanti = 255 - spettro_dominanti

    # --- tavola 3: ricostruzione da frequenze basse ---
    # mantieni solo le frequenze basse (struttura globale)
    # e ricostruisci l'immagine
    mask_bassa = np.zeros_like(magnitudine)
    cy, cx = h//2, w//2
    raggio = min(h,w)//8
    cv2.circle(mask_bassa, (cx,cy), raggio, 1, -1)
    fshift_bassa = fshift * mask_bassa
    f_ibassa = np.fft.ifftshift(fshift_bassa)
    img_bassa = np.abs(np.fft.ifft2(f_ibassa))
    img_bassa = cv2.normalize(
        img_bassa, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)
    ricostr_bassa = cv2.cvtColor(img_bassa, cv2.COLOR_GRAY2BGR)

    # --- tavola 4: ricostruzione da frequenze alte ---
    # mantieni solo le frequenze alte (dettagli e bordi)
    mask_alta = np.ones_like(magnitudine)
    cv2.circle(mask_alta, (cx,cy), raggio, 0, -1)
    fshift_alta = fshift * mask_alta
    f_ialta = np.fft.ifftshift(fshift_alta)
    img_alta = np.abs(np.fft.ifft2(f_ialta))
    img_alta = cv2.normalize(
        img_alta, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)
    ricostr_alta = cv2.cvtColor(img_alta, cv2.COLOR_GRAY2BGR)

    # --- profilo di frequenza ---
    # somma radiale dello spettro: quanto energia a ogni frequenza
    cy2, cx2 = log_mag.shape[0]//2, log_mag.shape[1]//2
    max_r = min(cy2, cx2)
    profilo = []
    for r in range(1, max_r):
        mask_anello = np.zeros_like(log_mag)
        cv2.circle(mask_anello,(cx2,cy2),r,1,1)
        energia = float(np.sum(log_mag * mask_anello))
        if energia > 0:
            profilo.append(energia)

    # normalizza profilo
    if profilo:
        profilo_norm = np.array(profilo)
        profilo_norm = profilo_norm / profilo_norm.max()
    else:
        profilo_norm = np.array([0])

    return spettro_bn, spettro_dominanti, ricostr_bassa, ricostr_alta, profilo_norm

def disegna_profilo(profilo, w, h):
    grafico = np.ones((h, w, 3), dtype=np.uint8)*255
    n = len(profilo)
    if n < 2:
        return grafico

    # asse
    cv2.line(grafico,(20,h-20),(w-10,h-20),(210,210,210),1)
    cv2.line(grafico,(20,10),(20,h-20),(210,210,210),1)

    pts = []
    for i, v in enumerate(profilo):
        x = 20 + int((i/max(1,n-1))*(w-30))
        y = 10 + int((1-v)*(h-30))
        pts.append((x,y))

    for i in range(1,len(pts)):
        cv2.line(grafico,pts[i-1],pts[i],(60,60,60),1)

    # evidenzia picchi
    for i in range(1,len(profilo)-1):
        if profilo[i]>profilo[i-1] and profilo[i]>profilo[i+1]:
            if profilo[i] > 0.7:
                cv2.circle(grafico,pts[i],3,(0,0,0),-1)

    cv2.putText(grafico,"profilo frequenze",
        (22,h-6),cv2.FONT_HERSHEY_SIMPLEX,0.3,(160,160,160),1)
    return grafico

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    print("processo: " + nome)
    img = cv2.imread(percorso)
    h, w = img.shape[:2]

    spettro, dominanti, bassa, alta, profilo = analizza_fourier(img)

    profilo_img = disegna_profilo(profilo, w, max(80, h//3))

    # --- tavola comparativa ---
    gap = 12
    riga1 = np.ones((h+30, w*3+gap*2, 3), dtype=np.uint8)*255
    riga1[:h, :w] = img
    riga1[:h, w+gap:w*2+gap] = spettro
    riga1[:h, w*2+gap*2:] = dominanti

    f = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(riga1,"originale",(6,h+20),f,0.4,(160,160,160),1)
    cv2.putText(riga1,"spettro fourier",(w+gap+6,h+20),f,0.4,(160,160,160),1)
    cv2.putText(riga1,"frequenze dominanti",(w*2+gap*2+6,h+20),f,0.4,(160,160,160),1)

    riga2 = np.ones((h+30, w*3+gap*2, 3), dtype=np.uint8)*255
    riga2[:h, :w] = bassa
    riga2[:h, w+gap:w*2+gap] = alta
    ph = profilo_img.shape[0]
    riga2[:ph, w*2+gap*2:w*3+gap*2] = profilo_img

    cv2.putText(riga2,"freq. basse (struttura)",(6,h+20),f,0.4,(160,160,160),1)
    cv2.putText(riga2,"freq. alte (dettagli)",(w+gap+6,h+20),f,0.4,(160,160,160),1)
    cv2.putText(riga2,"profilo energia",(w*2+gap*2+6,h+20),f,0.4,(160,160,160),1)

    comp_h = riga1.shape[0]+riga2.shape[0]+gap
    comp_w = max(riga1.shape[1], riga2.shape[1])
    comp = np.ones((comp_h, comp_w, 3), dtype=np.uint8)*255
    comp[:riga1.shape[0], :riga1.shape[1]] = riga1
    comp[riga1.shape[0]+gap:, :riga2.shape[1]] = riga2

    cv2.imwrite("fourier/"+nome+"_fourier.jpg", comp)
    cv2.imwrite
