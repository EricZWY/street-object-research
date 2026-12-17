import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
w=Path(r'E:\CodexWorkspace\StreetObject_DataPlan');o=w/'runs/vistas_detection_pilot';rs=[json.loads(x) for x in (o/'predictions.jsonl').read_text().splitlines()];allgt=[json.loads(x) for x in (w/'reports/vistas_preparation/training_instances.jsonl').read_text().splitlines()];selected={r['file_name'] for r in rs};sample=[r for r in allgt if r['file_name'] in selected][:30];checks=[]
for r in sample:
 f=w/'data/Vistas/v2_selected/training/v2.0/panoptic'/Path(r['file_name']).with_suffix('.png');a=np.array(Image.open(f)).astype(np.int32);ids=a[:,:,0]+256*a[:,:,1]+65536*a[:,:,2];yy,xx=np.where(ids==r['segment_id']);b=[int(xx.min()),int(yy.min()),int(xx.max()-xx.min()),int(yy.max()-yy.min())] if len(xx) else None;checks.append({'file':r['file_name'],'id':r['segment_id'],'area_match':len(xx)==r['area'],'bbox_match':b==r['bbox']})
(o/'pixel_checks.json').write_text(json.dumps(checks,indent=2));print('pixel checks',len(checks),'area',sum(c['area_match'] for c in checks),'bbox',sum(c['bbox_match'] for c in checks))
for j,cat in enumerate(['object--street-light','object--fire-hydrant','object--bike-rack']):
 r=next(r for r in rs if any(x['category']==cat for x in r['gt']));im=Image.open(w/'data/Vistas/v2_selected/training/images'/r['file_name']).convert('RGB');d=ImageDraw.Draw(im)
 for x in r['gt']:
  if x['category']==cat:d.rectangle(x['box'],outline='lime',width=6)
 for x in r['predictions']:
  if x['category']==cat:d.rectangle(x['box'],outline='red',width=6)
 im.thumbnail((1400,1000));im.save(o/f'case_{j}.jpg');print(j,cat,r['file_name'])
