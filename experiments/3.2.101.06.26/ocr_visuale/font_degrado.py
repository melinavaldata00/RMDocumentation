import cv2, numpy as np, os, pytesseract
from pytesseract import Output
from PIL import Image, ImageDraw, ImageFont
import glob

OUTPUT = "./font_degrado"
os.makedirs(OUTPUT, exist_ok=True)

LETTERE = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
STEPS = 10  # numero di step di degrado
SIZE = 300  # dimensione canvas per ogni lettera

def disegna_lettera(lettera, size=SIZE):
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("/Library/Fonts/Arial Bold.ttf", int(size*0.75))
    except:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", int(size*0.75))
        except:
            font = ImageFont.load_default()
    bbox = draw.textbbox((0,0), lettera, font=font)
    x = (size - (bbox[2]-bbox[0])) // 2 - bbox[0]
    y = (size - (bbox[3]-bbox[1])) // 2 - bbox[1]
    draw.text((x,y), lettera, font=font, fill=(0,0,0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def applica_contour(img, intensita):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    result = np.ones_like(img) * 255
    # spessore tratto decresce con intensità
    thickness = max(1, int(4 - intensita * 3.5))
    cv2.drawContours(result, contours, -1, (0,0,0), thickness)
    # frammentazione: rimuove porzioni di contorno
    if intensita > 0.3:
        gray_r = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        _, bin_r = cv2.threshold(gray_r, 127, 255, cv2.THRESH_BINARY_INV)
        kernel_size = max(3, int(intensita * 20))
        if kernel_size % 2 == 0: kernel_size += 1
        # erosione per frammentare
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        eroded = cv2.erode(bin_r, kernel, iterations=1)
        result = np.ones_like(img) * 255
        result[eroded > 0] = 0
    return result

def applica_dissolution(img, intensita):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
    result = np.ones_like(img) * 255
    # rimuove pixel progressivamente
    mask = binary > 0
    noise = np.random.random(binary.shape) > intensita * 0.9
    final_mask = mask & noise
    result[final_mask] = 0
    # aggiunge rumore strutturato
    if intensita > 0.4:
        noise_pts = np.random.random(binary.shape) < intensita * 0.05
        result[noise_pts] = [128,128,128]
    return result

def applica_gestural(img, intensita):
    h, w = img.shape[:2]
    result = np.ones_like(img) * 255
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # calcola flusso direzionale
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    angolo = np.arctan2(sobely, sobelx)
    magnitudine = np.sqrt(sobelx**2 + sobely**2)
    mag_norm = cv2.normalize(magnitudine, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    # distorce i pixel lungo la direzione del gradiente
    shift_amount = int(intensita * 15)
    if shift_amount > 0:
        map_x = np.zeros((h,w), dtype=np.float32)
        map_y = np.zeros((h,w), dtype=np.float32)
        for y in range(h):
            for x in range(w):
                if mag_norm[y,x] > 20:
                    ang = angolo[y,x]
                    dx = np.cos(ang) * shift_amount * intensita
                    dy = np.sin(ang) * shift_amount * intensita
                    map_x[y,x] = x + dx * (np.random.random()-0.5)*2
                    map_y[y,x] = y + dy * (np.random.random()-0.5)*2
                else:
                    map_x[y,x] = x
                    map_y[y,x] = y
        result = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                          borderValue=(255,255,255))
    else:
        result = img.copy()
    # aggiunge ondulazione baseline
    wave_amp = int(intensita * 20)
    if wave_amp > 0:
        shifted = np.ones_like(result) * 255
        for x in range(w):
            shift = int(np.sin(x * 0.05) * wave_amp)
            if shift >= 0:
                shifted[shift:, x] = result[:h-shift, x]
            else:
                shifted[:h+shift, x] = result[-shift:, x]
        result = shifted
    return result

def applica_fourier(img, intensita):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    h, w = gray.shape
    cy, cx = h//2, w//2
    # maschera che altera le frequenze in base all'intensità
    # bassa intensità: rimuove alte frequenze (blur bordi)
    # alta intensità: distorce anche le frequenze basse
    mask = np.ones((h,w), dtype=np.float32)
    if intensita < 0.5:
        # rimuove progressivamente le alte frequenze
        raggio = int((1-intensita*2) * min(h,w)//2)
        mask_tmp = np.zeros((h,w), dtype=np.float32)
        cv2.circle(mask_tmp, (cx,cy), max(1,raggio), 1, -1)
        mask = mask_tmp
    else:
        # distorce aggiungendo rumore nello spazio delle frequenze
        noise = np.random.random((h,w)).astype(np.float32) * intensita * 2
        mask = np.clip(mask + noise * 0.5, 0, 2)
    fshift_filtered = fshift * mask
    f_ishift = np.fft.ifftshift(fshift_filtered)
    img_back = np.abs(np.fft.ifft2(f_ishift))
    img_back = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(img_back, cv2.COLOR_GRAY2BGR)

def misura_ocr_conf(img, lettera):
    try:
        # ripete la lettera in riga per OCR più affidabile
        riga = np.ones((SIZE, SIZE*5, 3), dtype=np.uint8) * 255
        for i in range(5):
            riga[:, i*SIZE:(i+1)*SIZE] = img
        dati = pytesseract.image_to_data(riga, lang="eng",
            output_type=Output.DICT, config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        confs = [int(c) for c in dati["conf"] if int(c) > 0]
        return round(float(np.mean(confs)), 1) if confs else 0.0
    except:
        return 0.0

# genera tavole
for lettera in LETTERE:
    print("\n=== " + lettera + " ===")
    cart = os.path.join(OUTPUT, lettera)
    os.makedirs(cart, exist_ok=True)

    base = disegna_lettera(lettera)
    cv2.imwrite(os.path.join(cart, "step_00_originale.jpg"), base)

    frames = [base.copy()]
    confidenze = [misura_ocr_conf(base, lettera)]
    print("  step 0: conf=" + str(confidenze[0]))

    punto_soglia = None

    for step in range(1, STEPS+1):
        intensita = step / STEPS
        img = base.copy()

        # applica tutte e quattro in sequenza, intensità crescente
        img = applica_contour(img, intensita)
        img = applica_dissolution(img, intensita * 0.8)
        img = applica_gestural(img, intensita * 0.6)
        img = applica_fourier(img, intensita * 0.7)

        conf = misura_ocr_conf(img, lettera)
        frames.append(img.copy())
        confidenze.append(conf)

        fname = "step_"+str(step).zfill(2)+"_conf"+str(int(conf))+".jpg"
        cv2.imwrite(os.path.join(cart, fname), img)

        if punto_soglia is None and conf < 10:
            punto_soglia = step

        print("  step " + str(step) + ": conf=" + str(conf) + ("  ← SOGLIA" if punto_soglia==step else ""))

    # tavola comparativa orizzontale
    gap = 8
    n = len(frames)
    tot_w = SIZE*n + gap*(n-1)
    tavola = np.ones((SIZE+50, tot_w, 3), dtype=np.uint8)*255

    for i, (frame, conf) in enumerate(zip(frames, confidenze)):
        x = i*(SIZE+gap)
        tavola[:SIZE, x:x+SIZE] = frame
        # barra confidenza
        bar_w = int((conf/100)*SIZE)
        bar_color = (46,125,50) if conf>60 else (230,81,0) if conf>10 else (198,68,26)
        cv2.rectangle(tavola, (x,SIZE+8), (x+bar_w,SIZE+18), bar_color, -1)
        cv2.rectangle(tavola, (x,SIZE+8), (x+SIZE,SIZE+18), (200,200,200), 1)
        # etichetta
        label = "orig" if i==0 else str(i)
        cv2.putText(tavola, label, (x+4,SIZE+36),
            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150,150,150), 1)
        cv2.putText(tavola, str(int(conf))+"%", (x+4,SIZE+48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120,120,120), 1)
        # marca soglia
        if i == punto_soglia:
            cv2.rectangle(tavola, (x,0), (x+SIZE,SIZE), (198,68,26), 2)

    cv2.imwrite(os.path.join(cart, "tavola.jpg"), tavola)
    print("  soglia: step " + (str(punto_soglia) if punto_soglia else "non raggiunta"))

# tavola alfabeto completo a step 5 (metà degrado)
print("\nGenero tavola alfabeto completo...")
STEP_TARGET = 5
cols = 9
rows = (len(LETTERE)+cols-1)//cols
thumb = 120
gap = 6
alfabeto = np.ones((rows*(thumb+40)+gap, cols*(thumb+gap), 3), dtype=np.uint8)*255

for idx, lettera in enumerate(LETTERE):
    row = idx//cols
    col = idx%cols
    x = col*(thumb+gap)
    y = row*(thumb+40)+gap

    img = disegna_lettera(lettera, SIZE)
    intensita = STEP_TARGET/STEPS
    img = applica_contour(img, intensita)
    img = applica_dissolution(img, intensita*0.8)
    img = applica_gestural(img, intensita*0.6)
    img = applica_fourier(img, intensita*0.7)
    thumb_img = cv2.resize(img, (thumb,thumb))
    alfabeto[y:y+thumb, x:x+thumb] = thumb_img
    cv2.putText(alfabeto, lettera, (x+thumb//2-6, y+thumb+18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

cv2.imwrite(os.path.join(OUTPUT, "alfabeto_step5.jpg"), alfabeto)
print("Fatto! Apri: "+OUTPUT)
