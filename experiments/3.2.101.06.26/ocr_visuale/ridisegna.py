import pytesseract, os, glob, cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from pytesseract import Output

ITERAZIONI = 8
os.makedirs("loop", exist_ok=True)
immagini = []
for fmt in ["*.jpg","*.jpeg","*.png"]:
    immagini += glob.glob(fmt)

def ocr_ridisegna(img_array):
    h,w = img_array.shape[:2]
    dati = pytesseract.image_to_data(img_array, lang="ita+eng",
        output_type=Output.DICT, config="--psm 3")
    nuova = Image.new("RGB",(w,h),(255,255,255))
    testi = []
    for i in range(len(dati["text"])):
        t = dati["text"][i].strip()
        conf = int(dati["conf"][i])
        if not t or conf < 0: continue
        testi.append(t)
        x,y,bh = dati["left"][i],dati["top"][i],dati["height"][i]
        alpha = int(30+(conf/100)*225)
        fs = max(8,int(bh*0.85))
        try: font = ImageFont.truetype("/Library/Fonts/Arial.ttf",fs)
        except: font = ImageFont.load_default()
        tmp = Image.new("RGBA",(w,h),(255,255,255,0))
        ImageDraw.Draw(tmp).text((x,y),t,font=font,fill=(0,0,0,alpha))
        nuova = Image.alpha_composite(nuova.convert("RGBA"),tmp).convert("RGB")
    return np.array(nuova), " ".join(testi)

for percorso in immagini:
    nome = os.path.splitext(os.path.basename(percorso))[0]
    print("\n=== "+nome+" ===")
    cart = "loop/"+nome
    os.makedirs(cart, exist_ok=True)
    img = cv2.imread(percorso)
    cv2.imwrite(cart+"/iter_00.jpg", img)
    frames = [img.copy()]
    testi = []
    for it in range(1, ITERAZIONI+1):
        print("  iter "+str(it))
        img, t = ocr_ridisegna(img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        testi.append("iter "+str(it)+": "+t[:80])
        frames.append(img.copy())
        cv2.imwrite(cart+"/iter_"+str(it).zfill(2)+".jpg", img)
    # sinottica
    h,w = frames[0].shape[:2]
    sc = min(1.0,180/h)
    tw,th = int(w*sc),int(h*sc)
    sin = np.ones((th+30,(tw+8)*len(frames),3),dtype=np.uint8)*255
    for idx,fr in enumerate(frames):
        thumb = cv2.resize(fr,(tw,th))
        xo = idx*(tw+8)
        sin[:th,xo:xo+tw] = thumb
        cv2.putText(sin,str(idx),(xo+4,th+20),
            cv2.FONT_HERSHEY_SIMPLEX,0.4,(180,180,180),1)
    cv2.imwrite(cart+"/sinottica.jpg", sin)
    with open(cart+"/testi.txt","w") as f:
        f.write("\n".join(testi))
    print("  sinottica: "+cart+"/sinottica.jpg")
print("\nFatto!")
