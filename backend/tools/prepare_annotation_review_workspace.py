import csv, json, shutil
from pathlib import Path
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
IMPORTED = PROJECT / 'backend/datasets/colab_pilot_import/INSPECTRA_AI_PILOT_SOURCE_AWARE'
WORKSPACE = PROJECT / 'backend/datasets/annotation_review_workspace'
SOURCE = IMPORTED / 'selected_images'

if WORKSPACE.exists():
    raise SystemExit(f'Refusing to overwrite existing workspace: {WORKSPACE}')
WORKSPACE.mkdir(parents=True)
(WORKSPACE/'images').mkdir()
(WORKSPACE/'reviewed_labels').mkdir()
(WORKSPACE/'previews').mkdir()

def report_items(config):
    return json.loads((IMPORTED/'threshold_comparisons'/config/'pilot_report.json').read_text(encoding='utf-8'))['images']

a_items = {(x['source_class'], Path(x['source_image']).name): x for x in report_items('A')}
d_items = {(x['source_class'], Path(x['source_image']).name): x for x in report_items('D')}
records=[]
classes={'Corrosion':0,'Crack':1,'Dampness':2,'Spalling':3,'Vegetation':4}
for folder in sorted(SOURCE.iterdir()):
    if not folder.is_dir(): continue
    class_name=folder.name.capitalize(); class_id=classes[class_name]
    for source in sorted(folder.iterdir(), key=lambda p:p.name.casefold()):
        if source.suffix.lower() not in {'.jpg','.jpeg','.png'}: continue
        copied=WORKSPACE/'images'/folder.name/source.name; copied.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,copied)
        with Image.open(source) as im: width,height=im.size
        key=(class_name,source.name)
        for config,items in [('A',a_items),('D',d_items)]:
            item=items.get(key,{}); boxes=item.get('boxes',[])
            for index,box in enumerate(boxes):
                records.append({'id':f'{folder.name}__{source.stem}__{config}__{index}','image':f'images/{folder.name}/{source.name}','source_class':class_name,'source_class_id':class_id,'width':width,'height':height,'configuration':config,'candidate_index':index,'class_id':box['class_id'],'class_name':box['class_name'],'confidence':float(box.get('grounding_confidence',0.0)),'sam_confidence':float(box.get('sam_confidence',0.0)) if box.get('sam_confidence') is not None else None,'box_xyxy_pixels':[float(v) for v in box['box_xyxy_pixels']],'box_normalized':[float(v) for v in box.get('box_normalized',[])],'verification_status':'UNVERIFIED','status':'Needs correction','review_notes':''})
            if not boxes:
                records.append({'id':f'{folder.name}__{source.stem}__{config}__missing','image':f'images/{folder.name}/{source.name}','source_class':class_name,'source_class_id':class_id,'width':width,'height':height,'configuration':config,'candidate_index':None,'class_id':class_id,'class_name':class_name,'confidence':None,'sam_confidence':None,'box_xyxy_pixels':None,'box_normalized':None,'verification_status':'UNVERIFIED','status':'Missing detection','review_notes':''})

(WORKSPACE/'review_manifest.json').write_text(json.dumps({'status':'UNVERIFIED_REVIEW_REQUIRED','image_count':50,'classes':classes,'records':records,'instructions':'No candidate is accepted automatically. Explicitly review, correct/redraw, then export.'},indent=2),encoding='utf-8')
with (WORKSPACE/'review_summary.csv').open('w',newline='',encoding='utf-8') as f:
    fields=['id','image','source_class','configuration','class_name','status','confidence','sam_confidence','x1','y1','x2','y2','review_notes','verification_status']
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
    for r in records:
        b=r['box_xyxy_pixels'] or [None]*4
        w.writerow({**{k:r.get(k) for k in fields if k not in {'x1','y1','x2','y2'}},'x1':b[0],'y1':b[1],'x2':b[2],'y2':b[3]})
print(json.dumps({'workspace':str(WORKSPACE),'images':50,'review_records':len(records),'candidate_records':sum(r['box_xyxy_pixels'] is not None for r in records),'missing_records':sum(r['box_xyxy_pixels'] is None for r in records)},indent=2))
