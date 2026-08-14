import os, json

OUTPUT = "./archivio.html"

ESPERIMENTI = [
    {
        "id": "contour_loop",
        "cartella": "loop_contorni",
        "titolo": "Contour Loop",
        "sottotitolo": "How the machine redraws what it sees",
        "descrizione": """Each iteration, the machine extracts the outlines of the shapes it perceives 
in the image — then redraws them as pure lines on a white surface. 
The result is fed back into the same process. Over 10 iterations, the original writing dissolves: 
not because it is erased, but because the machine keeps reading its own misreadings. 
The <span class='mark'>marked iteration</span> indicates the dissolution point — 
the moment OCR confidence drops below 10%.""",
        "filtro": lambda f: f.startswith("iter_") and f.count("_")==1 and f.endswith(".jpg"),
        "singola": False,
    },
    {
        "id": "dissolution",
        "cartella": "dissoluzione",
        "titolo": "Dissolution",
        "sottotitolo": "Measuring the moment of unreadability",
        "descrizione": """The iterative process measured quantitatively. At each step, OCR confidence, 
pixel density, and horizontal projection variance are recorded. 
The dissolution point varies significantly across image types. 
Visually complex images dissolve faster — not because they contain less writing, 
but because their visual richness exceeds the statistical patterns the machine was trained to recognise.""",
        "filtro": lambda f: f.startswith("iter_") and f.count("_")==1 and f.endswith(".jpg"),
        "singola": False,
    },
    {
        "id": "gestural_flow",
        "cartella": "flusso",
        "titolo": "Gestural Flow",
        "sottotitolo": "The machine attempts to perceive the gesture behind the mark",
        "descrizione": """Using gradient orientation analysis, the machine maps the directional flow 
of each stroke — not what was written, but <em>how</em> it was written. 
Each image produces four readings: the original, an arrow field showing local stroke direction, 
streamlines following the dominant flow, and a block-averaged direction map. 
The coherence metric is nearly zero across all image types. 
The body that made the mark is entirely absent from the machine's reading.""",
        "filtro": lambda f: f.endswith("_comparativa.jpg"),
        "singola": True,
    },
    {
        "id": "fourier",
        "cartella": "fourier",
        "titolo": "Fourier Spectrum",
        "sottotitolo": "Writing as frequency — rhythm without meaning",
        "descrizione": """The Fourier transform decomposes each image into its frequency components — 
the hidden rhythms and periodicities in the visual field. 
Regular printed text produces a characteristic cross in the spectrum: 
strong horizontal energy from line repetition, strong vertical energy from character spacing. 
Asemic writing produces a more circular, diffuse spectrum — no dominant direction, no repetitive grid. 
The spectrum does not read the text. It reads the <em>structure of repetition</em> 
that underlies any act of writing — the rhythm that persists even when meaning is absent.""",
        "filtro": lambda f: f.endswith("_fourier.jpg"),
        "singola": True,
    },
]

DISSOLUZIONE = {
    "02":3,"03":7,"04":1,"05":3,"07":5,"08":6,"09":11,
    "10":1,"12":11,"13":1,"14":11,"16":1,
    "img20260327_13572664":11,"img20260327_13520915":7,
    "img20260327_13531884":5,"img20260327_13453632":2,
    "133391bb51b8f2ce8576e286299670df":11,
    "2898c79dfc5b496183c4fdd606e67c94":11,
    "043e4bfdd77cd4f86d04766030cdfba1":1,
    "9cf20b3bb8fa7144b9fd95f75b971d35":8,
    "6d61f38df0583d709b6859c95af4264d":2,
    "9b3d1aa45b7a2ed7c6c4b16522934999":3,
}

groups = {}
gc = [0]
def gid():
    gc[0] += 1
    return "g"+str(gc[0])

out = open(OUTPUT,"w",encoding="utf-8")

out.write("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>machine reading</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:ital,wght@0,300;0,400;1,300&display=swap');
*{box-sizing:border-box;margin:0;padding:0;}
html,body{background:#ffffff;color:#000000;font-family:'DM Mono',monospace;}
nav{position:sticky;top:0;z-index:100;background:#ffffff;border-bottom:1px solid #e0e0e0;
  padding:12px 40px;display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;}
.nav-t{font-size:11px;font-weight:300;color:#888;letter-spacing:0.12em;text-transform:uppercase;}
.nav-t strong{color:#000;font-weight:400;}
.nav-links{display:flex;gap:4px;flex-wrap:wrap;}
.nl{font-size:10px;padding:3px 10px;border:1px solid #e0e0e0;border-radius:2px;
  color:#888;cursor:pointer;background:none;transition:all 0.15s;}
.nl:hover{border-color:#000;color:#000;}
.intro{padding:72px 40px 52px;max-width:660px;}
.intro-lbl{font-size:10px;color:#bbb;letter-spacing:0.12em;text-transform:uppercase;margin-bottom:14px;}
.intro-title{font-size:28px;font-weight:300;line-height:1.2;margin-bottom:18px;letter-spacing:-0.01em;color:#000;}
.intro-body{font-size:12px;color:#555;line-height:1.9;font-weight:300;}
.intro-body em{font-style:italic;}
.exp{border-top:1px solid #e0e0e0;padding:56px 40px;}
.exp-hdr{display:grid;grid-template-columns:220px 1fr;gap:40px;margin-bottom:36px;align-items:start;}
@media(max-width:680px){.exp-hdr{grid-template-columns:1fr;gap:16px;}}
.exp-num{font-size:10px;color:#bbb;letter-spacing:0.1em;margin-bottom:6px;}
.exp-title{font-size:18px;font-weight:300;line-height:1.2;margin-bottom:4px;color:#000;}
.exp-sub{font-size:11px;color:#888;font-style:italic;}
.exp-desc{font-size:12px;color:#555;line-height:1.9;font-weight:300;}
.exp-desc .mark{color:#c8441a;}
.exp-desc em{font-style:italic;}
.sequences{display:flex;flex-direction:column;gap:24px;}
.sb-name{font-size:10px;color:#bbb;letter-spacing:0.04em;margin-bottom:6px;}
.seq{display:flex;gap:4px;overflow-x:auto;align-items:flex-end;padding-bottom:6px;}
.seq::-webkit-scrollbar{height:2px;}
.seq::-webkit-scrollbar-thumb{background:#e0e0e0;}
.si{height:90px;width:auto;flex-shrink:0;border:1px solid #e0e0e0;border-radius:1px;
  cursor:pointer;transition:opacity 0.15s,border-color 0.15s;object-fit:contain;background:#fff;}
.si:hover{border-color:#888;}
.si.diss{border-color:#c8441a;}
.si.after{opacity:0.2;}
.arr{font-size:10px;color:#ccc;align-self:center;flex-shrink:0;}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:10px;}
.gi-name{font-size:9px;color:#bbb;margin-bottom:4px;letter-spacing:0.04em;}
.gi-img{width:100%;border:1px solid #e0e0e0;border-radius:1px;cursor:pointer;
  display:block;transition:border-color 0.15s;}
.gi-img:hover{border-color:#888;}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin-top:14px;
  padding-top:12px;border-top:1px solid #e0e0e0;}
.li{display:flex;align-items:center;gap:6px;font-size:10px;color:#bbb;}
.ld{width:8px;height:8px;border-radius:50%;flex-shrink:0;}
.lb{display:none;position:fixed;inset:0;background:#fff;z-index:1000;flex-direction:column;}
.lb.open{display:flex;}
.lb-top{flex-shrink:0;height:44px;padding:0 20px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #e0e0e0;}
.lb-counter{font-size:10px;color:#bbb;letter-spacing:0.06em;}
.lb-close{font-size:11px;color:#888;cursor:pointer;background:none;border:none;letter-spacing:0.06em;}
.lb-close:hover{color:#000;}
.lb-center{flex:1;display:flex;align-items:center;justify-content:center;position:relative;overflow:hidden;padding:20px 60px;min-height:0;}
.lb-center img{max-width:100%;max-height:100%;object-fit:contain;display:block;}
.lb-nav{position:absolute;top:50%;transform:translateY(-50%);font-size:28px;color:#ccc;cursor:pointer;background:none;border:none;padding:12px;transition:color 0.15s;user-select:none;line-height:1;}
.lb-nav:hover{color:#000;}
.lb-nav:disabled{opacity:0.12;cursor:default;}
.lb-prev{left:0;}
.lb-next{right:0;}
.lb-bottom{flex-shrink:0;height:76px;padding:8px 16px;border-top:1px solid #e0e0e0;display:flex;gap:4px;overflow-x:auto;align-items:center;}
.lb-bottom::-webkit-scrollbar{height:2px;}
.lb-bottom::-webkit-scrollbar-thumb{background:#e0e0e0;}
.lb-thumb{height:52px;width:auto;flex-shrink:0;border:1px solid #e0e0e0;border-radius:1px;cursor:pointer;opacity:0.35;transition:opacity 0.15s,border-color 0.15s;object-fit:contain;background:#fff;}
.lb-thumb:hover{opacity:0.7;}
.lb-thumb.active{opacity:1;border-color:#000;}
footer{border-top:1px solid #e0e0e0;padding:28px 40px;
  font-size:10px;color:#bbb;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;}
</style>
</head>
<body>
<nav>
  <div class="nav-t"><strong>machine reading</strong> &mdash; visual archive</div>
  <div class="nav-links">
    <button class="nl" onclick="goTo('contour_loop')">contour loop</button>
    <button class="nl" onclick="goTo('dissolution')">dissolution</button>
    <button class="nl" onclick="goTo('gestural_flow')">gestural flow</button>
    <button class="nl" onclick="goTo('fourier')">fourier</button>
  </div>
</nav>
<div class="intro">
  <div class="intro-lbl">thesis research &mdash; 2026</div>
  <div class="intro-title">How does a machine read writing?</div>
  <div class="intro-body">
    This archive documents a series of experiments applying computer vision and OCR analysis 
    to different types of writing: printed text, asemic writing, typographic overlays, digitally degraded text.<br><br>
    Each experiment approaches the same question from a different angle: 
    not what the machine reads, but <em>how</em> it reads &mdash; and where it fails.<br><br>
    The machine does not understand writing. It recognises patterns. 
    These experiments make that distinction visible.
  </div>
</div>
""")

for idx, exp in enumerate(ESPERIMENTI):
    cart_root = "./"+exp["cartella"]
    num = str(idx+1).zfill(2)
    out.write(f'<div class="exp" id="{exp["id"]}">\n')
    out.write(f'<div class="exp-hdr">\n<div>')
    out.write(f'<div class="exp-num">experiment {num}</div>')
    out.write(f'<div class="exp-title">{exp["titolo"]}</div>')
    out.write(f'<div class="exp-sub">{exp["sottotitolo"]}</div>')
    out.write(f'</div>\n<div class="exp-desc">{exp["descrizione"]}</div>\n</div>\n')

    if exp["singola"]:
        if os.path.isdir(cart_root):
            files = sorted([f for f in os.listdir(cart_root) if exp["filtro"](f)])
            if files:
                g = gid()
                groups[g] = [exp["cartella"]+"/"+f for f in files]
                out.write('<div class="grid">\n')
                for i, f in enumerate(files):
                    src = exp["cartella"]+"/"+f
                    name = f.replace("_comparativa.jpg","").replace("_fourier.jpg","")
                    out.write(f'<div><div class="gi-name">{name}</div>')
                    out.write(f'<img class="gi-img" src="{src}" loading="lazy" onclick="openLB(\'{g}\',{i})"></div>\n')
                out.write('</div>\n')
    else:
        if os.path.isdir(cart_root):
            out.write('<div class="sequences">\n')
            for nome in sorted(os.listdir(cart_root)):
                cart = os.path.join(cart_root, nome)
                if not os.path.isdir(cart): continue
                files = sorted([f for f in os.listdir(cart) if exp["filtro"](f)])
                if len(files) < 2: continue
                diss = DISSOLUZIONE.get(nome)
                g = gid()
                groups[g] = [exp["cartella"]+"/"+nome+"/"+f for f in files]
                out.write(f'<div><div class="sb-name">{nome}</div><div class="seq">\n')
                for i, f in enumerate(files):
                    src = exp["cartella"]+"/"+nome+"/"+f
                    cls = ""
                    if diss is not None and i == diss: cls = " diss"
                    elif diss is not None and i > diss: cls = " after"
                    out.write(f'<img class="si{cls}" src="{src}" loading="lazy" onclick="openLB(\'{g}\',{i})">\n')
                    if i < len(files)-1:
                        out.write('<span class="arr">&#x203a;</span>\n')
                out.write('</div></div>\n')
            if exp["cartella"] == "loop_contorni":
                out.write("""<div class="legend">
  <div class="li"><div class="ld" style="background:#c8441a"></div>dissolution point &mdash; OCR confidence below 10%</div>
  <div class="li"><div class="ld" style="background:#e0e0e0;border:1px solid #aaa"></div>post-dissolution &mdash; machine reads its own output</div>
</div>\n""")
            out.write('</div>\n')

    out.write('</div>\n')

out.write("""
<div class="lb" id="lbox">
  <div class="lb-top">
    <span class="lb-counter" id="lb-ctr">1 / 1</span>
    <button class="lb-close" onclick="closeLB()">close &#x2715;</button>
  </div>
  <div class="lb-center">
    <img id="lb-img" src="" alt="">
    <button class="lb-nav lb-prev" id="lb-prev" onclick="stepLB(-1)">&#x2039;</button>
    <button class="lb-nav lb-next" id="lb-next" onclick="stepLB(1)">&#x203a;</button>
  </div>
  <div class="lb-bottom" id="lb-strip"></div>
</div>

<footer>
  <span>machine reading &mdash; visual archive</span>
  <span>thesis research, 2026</span>
</footer>

<script>
var G=""")
out.write(json.dumps(groups, ensure_ascii=True))
out.write(""";
var cg=null,ci=0;
function openLB(g,i){cg=g;ci=i;document.getElementById('lbox').classList.add('open');document.body.style.overflow='hidden';renderLB();scrollT();}
function closeLB(){document.getElementById('lbox').classList.remove('open');document.body.style.overflow='';}
function stepLB(d){var n=G[cg].length;ci=Math.max(0,Math.min(n-1,ci+d));renderLB();scrollT();}
function renderLB(){
  var imgs=G[cg],n=imgs.length;
  document.getElementById('lb-img').src=imgs[ci];
  document.getElementById('lb-ctr').textContent=(ci+1)+' / '+n;
  document.getElementById('lb-prev').disabled=ci===0;
  document.getElementById('lb-next').disabled=ci===n-1;
  var s=document.getElementById('lb-strip');
  s.innerHTML='';
  imgs.forEach(function(src,i){
    var t=document.createElement('img');
    t.src=src;t.className='lb-thumb'+(i===ci?' active':'');t.loading='lazy';
    t.onclick=(function(ii){return function(){ci=ii;renderLB();scrollT();};})(i);
    s.appendChild(t);
  });
}
function scrollT(){
  var s=document.getElementById('lb-strip');
  var th=s.querySelectorAll('.lb-thumb');
  if(th[ci])th[ci].scrollIntoView({behavior:'smooth',block:'nearest',inline:'center'});
}
document.addEventListener('keydown',function(e){
  if(!document.getElementById('lbox').classList.contains('open'))return;
  if(e.key==='Escape')closeLB();
  if(e.key==='ArrowRight')stepLB(1);
  if(e.key==='ArrowLeft')stepLB(-1);
});
function goTo(id){document.getElementById(id).scrollIntoView({behavior:'smooth'});}
</script>
</body>
</html>""")

out.close()
print("Saved: "+OUTPUT)
