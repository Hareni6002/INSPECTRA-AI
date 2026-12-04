"""Run one detection-only CPU pilot image and save an isolated result."""
import argparse, json, time
from pathlib import Path
from backend.services.detection_service import DetectionService

parser=argparse.ArgumentParser(); parser.add_argument('--image',required=True); parser.add_argument('--source-class',required=True); parser.add_argument('--output',required=True)
args=parser.parse_args(); image=Path(args.image); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
service=DetectionService(dino_checkpoint='backend/models/grounding_dino/groundingdino_swint_ogc.pth',sam_checkpoint='backend/models/sam/sam_vit_b_01ec64.pth',max_image_side=512)
started=time.perf_counter(); preview=out/(args.source_class+'__'+image.name)
try:
    result=service.predict(str(image),str(preview),enable_sam=False)
    record={'source_class':args.source_class.capitalize(),'image':str(image),'status':result.get('status'),'seconds':round(time.perf_counter()-started,3),'detections':result.get('detections',[]),'filtered_counts':result.get('filtered_counts',{}),'timings':result.get('timings',{})}
except Exception as exc:
    record={'source_class':args.source_class.capitalize(),'image':str(image),'status':'failed','seconds':round(time.perf_counter()-started,3),'detections':[],'error':str(exc)}
(out/(args.source_class+'__'+image.stem+'.json')).write_text(json.dumps(record,indent=2),encoding='utf-8'); print(json.dumps(record,indent=2))
