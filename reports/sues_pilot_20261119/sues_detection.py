from pathlib import Path
import json,time,hashlib
import torch
from ultralytics import YOLOWorld
b=Path(r'E:\CodexWorkspace\StreetObject_DataPlan');o=b/'reports/sues_pilot_20261119';o.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(4);torch.manual_seed(17);torch.cuda.set_per_process_memory_fraction(.5)
w=b/'weights/YOLOWorld/yolov8l-worldv2.pt';m=YOLOWorld(str(w));classes=['street light','traffic sign','traffic light','bench','trash can','fire hydrant','utility box','manhole cover','bicycle rack','mailbox','billboard','phone booth','logo'];m.set_classes(classes)
rows=[];start=time.time()
for size in [512,1024]:
 for s in range(1,201,20):
  p=b/'data/SUES-200-512x512/drone_view_512'/f'{s:04}'/'150/0.jpg'
  while not p.exists():time.sleep(1)
  r=m.predict(str(p),imgsz=size,conf=.1,iou=.7,max_det=100,device=0,half=False,verbose=False)[0]
  r.save(filename=str(o/f'detect_{s:04}_{size}.jpg'))
  rows.append(dict(scene=f'{s:04}',size=size,boxes=r.boxes.xyxy.cpu().tolist(),scores=r.boxes.conf.cpu().tolist(),classes=[classes[int(c)] for c in r.boxes.cls]))
  print(f'Detection {len(rows)}/20 size={size} scene={s} boxes={len(r.boxes)} elapsed={time.time()-start:.0f}s',flush=True)
(o/'detection.json').write_text(json.dumps(dict(parameters=dict(model=str(w),sha256=hashlib.sha256(w.read_bytes()).hexdigest(),classes=classes,imgsz=[512,1024],conf=.1,iou=.7,max_det=100,batch=1,epochs=0,precision='FP32',seed=17),rows=rows,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20),indent=2),encoding='utf8')
