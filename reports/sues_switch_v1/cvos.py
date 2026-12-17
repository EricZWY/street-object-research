import json,sys,time,subprocess
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,torch
b=Path(__file__).resolve().parents[2];o=Path(__file__).parent;r=b/'data/SUES-200-512x512'
# Coordinates on 256px screening images, fixed before scoring.
labels={int(k):v for k,v in json.loads((o/'labels.json').read_text()).items()}
src=(b/'scripts/sues_drone_transfer.py').read_text(encoding='utf-8-sig')
# Reuse fixed official initialization, including strict loading and anchors.
exec(src[src.index('from unittest.mock'):src.index("b=Path(")]+src[src.index('sys.path.insert'):src.index('scenes=list')])
rows=[]
for s,targets in labels.items():
 sat=Image.open(r/'satellite-view'/f'{s:04}'/'0.png').convert('RGB');ref=tr(sat.resize((1024,1024),Image.Resampling.BILINEAR))[None].cuda()
 for target,(point,box) in enumerate(targets):
  q=Image.open(r/'drone_view_512'/f'{s:04}'/'150/0.jpg').convert('RGB').resize((256,256),Image.Resampling.BILINEAR);x,y=point
  prompt=((1-np.hypot(yy-y,xx-x)/np.hypot(256,256))**2).astype('float32')
  with torch.inference_mode():
   out=m(tr(q)[None].cuda(),ref,torch.from_numpy(prompt)[None].cuda())[0].reshape(1,9,5,64,64);gt=torch.tensor([box],device='cuda').float()*4;dummy=torch.zeros(1,device='cuda',dtype=torch.long);pred=eval_iou_acc(out,gt,anchors,dummy,dummy,1024,[.5])[4][0].cpu().numpy()/4
  a=np.array(box);intersection=np.maximum(0,np.minimum(a[2:],pred[2:])-np.maximum(a[:2],pred[:2])).prod();iou=float(intersection/(np.prod(a[2:]-a[:2])+np.prod(pred[2:]-pred[:2])-intersection));rows.append(dict(scene=s,target=target,iou=iou,box=pred.tolist()))
(o/'cvos_results.json').write_text(json.dumps(rows,indent=2));print('COMPLETE',len(rows))
