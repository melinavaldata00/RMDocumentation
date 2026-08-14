cd ~/ocr_visuale && python3 << 'PYEOF'
import os, base64, json

ROOT = os.path.expanduser("~/ocr_visuale")
OUTPUT = os.path.expanduser("~/ocr_visuale/tool_visuale.html")

# raccogli sequenze
sequenze = []

# definisce quali file prendere per tipo
regole = {
    "loop_contorni": lambda f: f.startswith("iter_") and not "_" in f.replace("iter_","").replace(".jpg",""),
    "loop_flusso":   lambda f: f.startswith("iter_") and f.endswith("_orig.jpg"),
    "loop_fourier":  lambda f: f.startswith("iter_") and f.endswith("_orig.jpg"),
    "dissoluzione":  lambda f: f.startswith("iter_") and f.endswith(".jpg") and f.count("_")==1,
    "loop":          lambda f: f.startswith("iter_") and f.endswith(".jpg") and f.count("_")==1,
}

for tipo in regole:
    tipo_path = os.path.join(ROOT, tipo)
    if not os.path.isdir(tipo_path):
        continue
    for nome in sorted(os.listdir(tipo_path)):
        cart = os.path.join(tipo_path, nome)
        if not os.path.isdir(cart):
            continue
        files = sorted([f for f in os.listdir(cart) if regole[tipo](f)])
        if len(files) < 2:
            continue
        print(tipo+"/"+nome+" — "+str(len(files))+" frame")
        imgs = []
        for f in files:
            with open(os.path.join(cart,f),"rb") as fh:
                imgs.append(base64.b64encode(fh.read()).decode("utf-8"))
        sin = None
        for candidate in ["sinottica.jpg","sinottica_doppia.jpg"]:
            p = os.path.join(cart, candidate)
            if os.path.exists(p):
                with open(p,"rb") as fh:
                    sin = base64.b64encode(fh.read()).decode("utf-8")
                break
        sequenze.append({"tipo":tipo,"nome":nome,"imgs":imgs,"sin":sin})

print("\n"+str(len(sequenze))+" sequenze totali")

dissoluzione = {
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

seq_json = json.dumps(sequenze)
dis_json = json.dumps(dissoluzione)

html = """<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>machine reading</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400&display=swap');
*{box-sizing:border-box;margin:0;padding:0;}
:root{--bg:#f4f2ed;--ink:#1a1a18;--il:#8a8880;--ix:#c0beb8;--br:#dddbd4;--wh:#fdfcf9;--ac:#c8441a;--mo:'DM Mono',monospace;}
body{background:var(--bg);color:var(--ink);font-family:var(--mo);min-height:100vh;}
.shell{max-width:1200px;margin:0 auto;padding:28px 20px 80px;}

.hdr{display:flex;align-items:baseline;justify-content:space-between;
  border-bottom:1px solid var(--br);padding-bottom:10px;margin-bottom:20px;flex-wrap:wrap;gap:8px;}
.hdr-t{font-size:11px;font-weight:300;color:var(--il);letter-spacing:0.1em;text-transform:uppercase;}
.hdr-t strong{color:var(--ink);font-weight:400;}
.hdr-c{font-size:10px;color:var(--ix);}

.filters{display:flex;gap:5px;margin-bottom:14px;flex-wrap:wrap;}
.fb{font-size:10px;padding:3px 10px;border:1px solid var(--br);border-radius:2px;
  cursor:pointer;color:var(--il);background:var(--wh);}
.fb:hover{border-color:var(--ink);color:var(--ink);}
.fb.on{background:var(--ink);color:var(--wh);border-color:var(--ink);}

.index{display:flex;gap:5px;flex-wrap:wrap;margin-bottom:24px;}
.ib{font-size:10px;padding:4px 10px;border:1px solid var(--br);border-radius:2px;
  cursor:pointer;color:var(--il);background:var(--wh);}
.ib:hover{border-color:var(--ink);color:var(--ink);}
.ib.on{background:var(--ink);color:var(--wh);border-color:var(--ink);}
.ib.df{border-left:2px solid var(--ac);}
.ib.ds{border-left:2px solid #3a6b40;}
.ib.hid{display:none;}

.viewer{background:var(--wh);border:1px solid var(--br);border-radius:4px;overflow:hidden;}
.vhd{padding:10px 16px;border-bottom:1px solid var(--br);
  display:flex;align-items:center;gap:8px;flex-wrap:wrap;}
.vname{font-size:11px;color:var(--ink);flex:1;}
.vtype{font-size:10px;padding:2px 7px;border-radius:2px;background:var(--bg);color:var(--il);}
.vdiss{font-size:10px;padding:2px 8px;border-radius:2px;}
.vdiss.f{background:#fde8e2;color:var(--ac);}
.vdiss.m{background:#f0ede4;color:var(--il);}
.vdiss.s{background:#e4ede6;color:#3a6b40;}
.vtabs{display:flex;gap:5px;padding:7px 16px;border-bottom:1px solid var(--br);}
.vt{font-size:10px;padding:3px 10px;border:1px solid var(--br);
  border-radius:2px;cursor:pointer;color:var(--il);background:none;}
.vt.on{background:var(--ink);color:var(--wh);border-color:var(--ink);}

.seq-wrap{padding:16px;overflow-x:auto;}
.seq{display:flex;gap:6px;align-items:flex-end;min-width:max-content;}
.si{display:flex;flex-direction:column;align-items:center;gap:4px;cursor:pointer;}
.si img{height:130px;width:auto;max-width:130px;border:1px solid var(--br);
  border-radius:2px;object-fit:contain;background:#fff;transition:border-color 0.15s;}
.si img:hover{border-color:var(--il);}
.si img.act{border-color:var(--ac);box-shadow:0 0 0 1px var(--ac);}
.si img.dis{opacity:0.3;}
.si span{font-size:9px;color:var(--ix);}
.si span.mk{color:var(--ac);}
.arr{font-size:11px;color:var(--ix);align-self:center;margin-bottom:14px;flex-shrink:0;}

.fv{display:none;padding:16px;border-top:1px solid var(--br);gap:16px;align-items:flex-start;flex-wrap:wrap;}
.fv.open{display:flex;}
.fv img{max-height:480px;max-width:100%;border:1px solid var(--br);border-radius:2px;flex:1;min-width:180px;object-fit:contain;}
.fv-info{font-size:11px;color:var(--il);line-height:1.9;min-width:150px;max-width:200px;}
.fv-info strong{color:var(--ink);font-weight:400;display:block;margin-bottom:8px;font-size:12px;}
.fv-info .ac{color:var(--ac);}

.sw{padding:16px;}
.sw img{width:100%;border:1px solid var(--br);border-radius:2px;}
.es{padding:50px;text-align:center;font-size:11px;color:var(--ix);font-style:italic;}
</style>
</head>
<body>
<div class="shell">
<div class="hdr">
  <div class="hdr-t"><strong>machine reading</strong> — dissoluzione visiva della scrittura</div>
  <div class="hdr-c" id="cnt">—</div>
</div>
<div class="filters">
  <button class="fb on" onclick="fil('all')">tutto</button>
  <button class="fb" onclick="fil('loop_contorni')">contorni</button>
  <button class="fb" onclick="fil('loop_flusso')">flusso</button>
  <button class="fb" onclick="fil('loop_fourier')">fourier</button>
  <button class="fb" onclick="fil('dissoluzione')">dissoluzione</button>
  <button class="fb" onclick="fil('loop')">loop</button>
</div>
<div class="index" id="idx"></div>
<div class="viewer" id="vw"><div class="es">seleziona un'immagine</div></div>
</div>
<script>
const S=""" + seq_json + """;
const D=""" + dis_json + """;
let cur=null,mode='seq',selIt=null;

function gd(n){return D[n]||null;}
function spd(d){if(!d)return 'm';if(d<=3)return 'f';if(d>=8)return 's';return 'm';}

function fil(f){
  document.querySelectorAll('.fb').forEach(b=>{
    const map={'all':'tutto','loop_contorni':'contorni','loop_flusso':'flusso',
               'loop_fourier':'fourier','dissoluzione':'dissoluzione','loop':'loop'};
    b.classList.toggle('on',map[f]===b.textContent.trim());
  });
  let v=0;
  document.querySelectorAll('.ib').forEach(b=>{
    const show=f==='all'||b.dataset.tipo===f;
    b.classList.toggle('hid',!show);
    if(show)v++;
  });
  document.getElementById('cnt').textContent=v+' sequenze';
}

function build(){
  const idx=document.getElementById('idx');
  document.getElementById('cnt').textContent=S.length+' sequenze';
  S.forEach((s,i)=>{
    const d=gd(s.nome),sp=spd(d);
    const b=document.createElement('button');
    b.className='ib'+(sp==='f'?' df':sp==='s'?' ds':'');
    b.dataset.tipo=s.tipo;
    const lbl=s.nome.length>16?s.nome.substring(0,14)+'…':s.nome;
    b.textContent=lbl;
    b.title=s.tipo+'/'+s.nome;
    b.onclick=()=>open(i,b);
    idx.appendChild(b);
  });
}

function open(i,b){
  document.querySelectorAll('.ib').forEach(x=>x.classList.remove('on'));
  b.classList.add('on');
  cur=i;mode='seq';selIt=null;render();
}

function render(){
  const s=S[cur],d=gd(s.nome),sp=spd(d);
  const v=document.getElementById('vw');
  v.innerHTML=`
    <div class="vhd">
      <span class="vname">${s.nome}</span>
      <span class="vtype">${s.tipo}</span>
      ${d?'<span class="vdiss '+sp+'">dissoluzione iter '+d+'</span>':''}
    </div>
    <div class="vtabs">
      <button class="vt ${mode==='seq'?'on':''}" onclick="setMode('seq')">sequenza</button>
      ${s.sin?'<button class="vt '+(mode==='sin'?'on':'')+'" onclick="setMode(\'sin\')">sinottica</button>':''}
    </div>
    <div id="mc"></div>`;
  rmode();
}

function setMode(m){mode=m;selIt=null;render();}

function rmode(){
  const s=S[cur],d=gd(s.nome),mc=document.getElementById('mc');
  if(mode==='seq'){
    let h='<div class="seq-wrap"><div class="seq">';
    s.imgs.forEach((b64,i)=>{
      const isDiss=d&&i===d,after=d&&i>d,act=selIt===i;
      h+=`<div class="si" onclick="sel(${i})">
        <img src="data:image/jpeg;base64,${b64}"
             class="${act?'act':''}${after?' dis':''}" loading="lazy">
        <span class="${isDiss?'mk':''}">${i===0?'orig':isDiss?'▸'+i:''+i}</span>
      </div>`;
      if(i<s.imgs.length-1)h+='<span class="arr">›</span>';
    });
    h+='</div></div>';
    if(selIt!==null){
      const isDiss=d&&selIt===d,after=d&&selIt>d;
      h+=`<div class="fv open">
        <img src="data:image/jpeg;base64,${s.imgs[selIt]}" loading="lazy">
        <div class="fv-info">
          <strong>${selIt===0?'originale':'iterazione '+selIt}</strong>
          ${isDiss?'<span class="ac">punto di dissoluzione</span><br>':''}
          ${after?'<span style="color:var(--ix)">dopo la dissoluzione</span><br>':''}
          ${selIt===0?'immagine originale'
            :'la macchina ha riletto i propri contorni '+selIt+' volt'+(selIt===1?'a':'e')}
          ${d?'<br><br>dissoluzione: iter '+d:''}
        </div>
      </div>`;
    }
    mc.innerHTML=h;
  } else if(mode==='sin'&&s.sin){
    mc.innerHTML=`<div class="sw"><img src="data:image/jpeg;base64,${s.sin}" loading="lazy"></div>`;
  }
}

function sel(i){selIt=selIt===i?null:i;rmode();}
build();
<\/script>
</body>
</html>"""

with open(OUTPUT,"w",encoding="utf-8") as f:
    f.write(html)

mb=round(os.path.getsize(OUTPUT)/1024/1024,1)
print("Salvato: "+OUTPUT)
print("Dimensione: "+str(mb)+" MB")
PYEOF
