from __future__ import annotations
import csv, json
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory, render_template_string

ROOT=Path(__file__).resolve().parents[2]/'backend/datasets/annotation_review_workspace'
MANIFEST=ROOT/'review_manifest.json'; DECISIONS=ROOT/'review_decisions.json'
app=Flask(__name__)

def manifest(): return json.loads(MANIFEST.read_text(encoding='utf-8'))
def decisions(): return json.loads(DECISIONS.read_text(encoding='utf-8')) if DECISIONS.exists() else {}
def write_summary(records, decisions_map):
    fields=['id','image','source_class','configuration','class_name','status','confidence','sam_confidence','x1','y1','x2','y2','review_notes','verification_status']
    with (ROOT/'review_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in records:
            x=dict(r); x.update(decisions_map.get(r['id'],{})); b=x.get('box_xyxy_pixels') or [None]*4
            w.writerow({'id':r['id'],'image':r['image'],'source_class':r['source_class'],'configuration':r['configuration'],'class_name':x.get('class_name',r['class_name']),'status':x.get('status',r['status']),'confidence':x.get('confidence',r['confidence']),'sam_confidence':x.get('sam_confidence',r['sam_confidence']),'x1':b[0],'y1':b[1],'x2':b[2],'y2':b[3],'review_notes':x.get('review_notes',''),'verification_status':'UNVERIFIED'})

@app.get('/api/manifest')
def api_manifest(): return jsonify(manifest())
@app.get('/api/decisions')
def api_decisions(): return jsonify(decisions())
@app.post('/api/review')
def api_review():
    body=request.get_json(force=True); rid=body.get('id'); records={r['id']:r for r in manifest()['records']}
    if rid not in records: return jsonify({'error':'unknown review id'}),400
    status=body.get('status'); allowed={'Accepted','Rejected','Needs correction','Missing detection'}
    if status not in allowed: return jsonify({'error':'invalid status'}),400
    box=body.get('box_xyxy_pixels')
    if status=='Accepted' and (not isinstance(box,list) or len(box)!=4): return jsonify({'error':'accepted records require a drawn or corrected box'}),400
    if box is not None:
        w,h=records[rid]['width'],records[rid]['height']; x1,y1,x2,y2=[float(v) for v in box]
        if not (0<=x1<x2<=w and 0<=y1<y2<=h): return jsonify({'error':'invalid box coordinates'}),400
        box=[x1,y1,x2,y2]; norm=[(x1+x2)/2/w,(y1+y2)/2/h,(x2-x1)/w,(y2-y1)/h]
    else: norm=None
    dm=decisions(); dm[rid]={'status':status,'class_id':int(body.get('class_id',records[rid]['class_id'])),'class_name':body.get('class_name',records[rid]['class_name']),'box_xyxy_pixels':box,'box_normalized':norm,'review_notes':body.get('review_notes',''),'verification_status':'UNVERIFIED'}
    DECISIONS.write_text(json.dumps(dm,indent=2),encoding='utf-8'); write_summary(manifest()['records'],dm); return jsonify(dm[rid])
@app.post('/api/export')
def api_export():
    dm=decisions(); records=manifest()['records']; out=ROOT/'reviewed_labels'; out.mkdir(exist_ok=True)
    grouped={}
    for r in records:
        d=dm.get(r['id']);
        if d and d.get('status')=='Accepted' and d.get('box_normalized'): grouped.setdefault(r['image'],[]).append(d)
    for image,items in grouped.items():
        p=out/(Path(image).stem+'.txt'); p.write_text(''.join(f"{x['class_id']} {x['box_normalized'][0]:.6f} {x['box_normalized'][1]:.6f} {x['box_normalized'][2]:.6f} {x['box_normalized'][3]:.6f} # UNVERIFIED_REVIEWED\\n" for x in items),encoding='utf-8')
    write_summary(records,dm); return jsonify({'exported_images':len(grouped),'labels_directory':str(out),'status':'UNVERIFIED_REVIEW_EXPORT'})

HTML=r'''<!doctype html><html><head><meta charset="utf-8"><title>INSPECTRA AI Review</title><style>
body{font-family:Arial;margin:0;background:#10151d;color:#eaf0f6}header{padding:14px 22px;background:#192330;display:flex;gap:18px;align-items:center}button,select,textarea{background:#263646;color:#fff;border:1px solid #52677c;border-radius:5px;padding:7px}main{display:grid;grid-template-columns:260px 1fr 360px;gap:14px;padding:14px}.panel{background:#17212c;border-radius:8px;padding:12px}.images{max-height:calc(100vh - 100px);overflow:auto}.imgitem{padding:8px;border-bottom:1px solid #324252;cursor:pointer}.imgitem.active{background:#31516c}.views{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.view{background:#0d1117;padding:6px}.view canvas,.view img{width:100%;display:block;background:#000}.view h3{font-size:13px;margin:4px}.records{max-height:48vh;overflow:auto}.record{padding:8px;border:1px solid #35475a;margin:6px 0;border-radius:5px;font-size:12px;cursor:pointer}.record.selected{border-color:#4de1a5}.status{font-weight:bold}.green{color:#4de1a5}.red{color:#ff7676}.yellow{color:#ffd166}.muted{color:#9fb0c0;font-size:12px}.controls{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}.draw{border-color:#4de1a5}textarea{width:100%;box-sizing:border-box;min-height:55px}</style></head><body>
<header><b>INSPECTRA AI — 50-image annotation review</b><span id="count" class="muted"></span><button onclick="exportLabels()">Export accepted YOLO</button></header><main><section class="panel images"><h3>Source images</h3><div id="imageList"></div></section><section class="panel"><div class="views"><div class="view"><h3>Original</h3><img id="original"></div><div class="view"><h3>Configuration A</h3><canvas id="canvasA"></canvas></div><div class="view"><h3>Configuration D</h3><canvas id="canvasD"></canvas></div></div><h3>Review / correction canvas</h3><canvas id="reviewCanvas" class="draw"></canvas><div class="controls"><select id="classSelect"><option>Corrosion</option><option>Crack</option><option>Dampness</option><option>Spalling</option><option>Vegetation</option></select><button onclick="useDrawnBox()">Use drawn box</button><button onclick="clearDrawn()">Clear drawing</button></div><p class="muted">Click and drag on the review canvas to redraw a box. Selecting Accepted always requires an explicit box.</p></section><section class="panel"><h3 id="title">Select an image</h3><div id="records" class="records"></div><div id="editor" style="display:none"><p>Selected: <b id="selectedLabel"></b></p><div class="controls"><button onclick="setStatus('Accepted')" class="green">Accepted</button><button onclick="setStatus('Rejected')" class="red">Rejected</button><button onclick="setStatus('Needs correction')" class="yellow">Needs correction</button><button onclick="setStatus('Missing detection')">Missing detection</button></div><textarea id="notes" placeholder="Review notes"></textarea><button onclick="saveReview()">Save review decision</button></div></section></main><script>
let data,dm={},current=null,selected=null,drawn=null; const $=id=>document.getElementById(id); const colors={Corrosion:'#ff9f43',Crack:'#54a0ff',Dampness:'#48dbfb',Spalling:'#ff6b6b',Vegetation:'#1dd1a1'};
async function init(){data=await (await fetch('/api/manifest')).json();dm=await (await fetch('/api/decisions')).json();$('count').textContent=data.image_count+' images; all candidates UNVERIFIED'; let imgs=[...new Map(data.records.map(r=>[r.image,r])).values()]; $('imageList').innerHTML=imgs.map(r=>`<div class="imgitem" id="i-${CSS.escape(r.image)}" onclick="selectImage('${r.image.replaceAll("'","\\'")}')">${r.source_class}<br><span class="muted">${r.image.split('/').pop()}</span></div>`).join('');if(imgs.length)selectImage(imgs[0].image)}
function records(){return data.records.filter(r=>r.image===current)}
function selectImage(image){current=image;selected=null;drawn=null;$('title').textContent=image.split('/').pop();document.querySelectorAll('.imgitem').forEach(x=>x.classList.remove('active'));let el=document.getElementById('i-'+CSS.escape(image));if(el)el.classList.add('active');let im=new Image();im.onload=()=>{for(let id of ['canvasA','canvasD','reviewCanvas']){let c=$(id);c.width=im.naturalWidth;c.height=im.naturalHeight} $('original').src=im.src;draw('canvasA','A');draw('canvasD','D');draw('reviewCanvas','review')};im.src='/images/'+image.replace(/^images\//,'') ;renderRecords()}
function draw(id,config){let c=$(id),ctx=c.getContext('2d'),im=new Image();im.onload=()=>{ctx.drawImage(im,0,0,c.width,c.height);records().filter(r=>config==='review'?false:r.configuration===config).forEach(r=>{let d=dm[r.id]||r;if(!d.box_xyxy_pixels)return;let b=d.box_xyxy_pixels;ctx.strokeStyle=colors[d.class_name]||'#fff';ctx.lineWidth=5;ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);ctx.fillStyle=ctx.strokeStyle;ctx.font='18px Arial';ctx.fillText(`${d.class_name} ${(d.confidence??0).toFixed(2)}`,b[0],Math.max(18,b[1]-4))})};im.src='/images/'+current.replace(/^images\//,'')}
function renderRecords(){let rs=records();$('records').innerHTML=rs.map(r=>{let d=dm[r.id]||r;return `<div class="record ${selected===r.id?'selected':''}" onclick="selectRecord('${r.id.replaceAll("'","\\'")}')"><b>${r.configuration}</b> · ${d.class_name} · ${d.confidence==null?'no candidate':d.confidence.toFixed(2)}<br><span class="status">${d.status}</span></div>`}).join('');$('editor').style.display=selected?'block':'none'}
function selectRecord(id){selected=id;let d=dm[id]||data.records.find(r=>r.id===id);$('selectedLabel').textContent=`${d.configuration} / ${d.class_name}`;$('notes').value=d.review_notes||'';renderRecords();drawReview()}
function drawReview(){draw('reviewCanvas','review');if(!selected)return;let c=$('reviewCanvas'),ctx=c.getContext('2d'),d=dm[selected]||data.records.find(r=>r.id===selected),b=drawn||d.box_xyxy_pixels;if(b){ctx.strokeStyle='#fff';ctx.lineWidth=6;ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1])}}
let down=null; $('reviewCanvas').addEventListener('pointerdown',e=>{let r=$('reviewCanvas').getBoundingClientRect();down=[(e.clientX-r.left)*$('reviewCanvas').width/r.width,(e.clientY-r.top)*$('reviewCanvas').height/r.height]}); $('reviewCanvas').addEventListener('pointerup',e=>{if(!down)return;let r=$('reviewCanvas').getBoundingClientRect(),x=(e.clientX-r.left)*$('reviewCanvas').width/r.width,y=(e.clientY-r.top)*$('reviewCanvas').height/r.height;drawn=[Math.min(down[0],x),Math.min(down[1],y),Math.max(down[0],x),Math.max(down[1],y)];down=null;drawReview()});
function clearDrawn(){drawn=null;drawReview()} function useDrawnBox(){if(!selected||!drawn)return alert('Select a candidate and draw a box first');let d=dm[selected]||data.records.find(r=>r.id===selected);d.box_xyxy_pixels=drawn;d.class_name=$('classSelect').value;d.class_id={Corrosion:0,Crack:1,Dampness:2,Spalling:3,Vegetation:4}[d.class_name];d.status='Needs correction';dm[selected]=d;renderRecords();drawReview();alert('Corrected box staged. Save the review decision.')}
function setStatus(s){if(!selected)return;let d=dm[selected]||data.records.find(r=>r.id===selected);d.status=s;dm[selected]=d;renderRecords()} async function saveReview(){if(!selected)return;let d=dm[selected]||data.records.find(r=>r.id===selected);let b=d.box_xyxy_pixels;if(d.status==='Accepted'&&!b)return alert('Accepted requires a drawn/corrected box.');let res=await fetch('/api/review',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:selected,status:d.status,class_id:d.class_id,class_name:d.class_name,box_xyxy_pixels:b,review_notes:$('notes').value})});let out=await res.json();if(out.error)return alert(out.error);dm[selected]=out;renderRecords();alert('Saved. Still marked UNVERIFIED until dataset governance approval.')}
async function exportLabels(){let r=await fetch('/api/export',{method:'POST'});alert(JSON.stringify(await r.json(),null,2))} init();</script></body></html>'''

@app.get('/')
def index(): return render_template_string(HTML)
@app.get('/images/<path:name>')
def images(name): return send_from_directory(ROOT/'images',name)

if __name__=='__main__':
    print(f'Review workspace: {ROOT}')
    print('Open http://127.0.0.1:5055')
    app.run(host='127.0.0.1',port=5055,debug=False)
