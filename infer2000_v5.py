import ast,sys,json,time,contextlib,io,hashlib,traceback
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np,torch
from ultralytics import YOLOWorld
from ultralytics.utils.ops import non_max_suppression
from torchvision.ops import batched_nms
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
W=Path(r'E:\CodexWorkspace\StreetObject_DataPlan')
run=Path(__file__).parent/'single2000_v5_results'
run.mkdir(exist_ok=True)
sys.path.insert(0,str(W/'scripts'))
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(n,v):(run/n).write_text(json.dumps(v,indent=2),encoding='utf-8')
def log(s):
 print(s,flush=True)
 with (run/'run.log').open('a',encoding='utf-8') as f:f.write(str(s)+'\n')
phase_starts={}
def progress(tag,n,total,detail):
 elapsed=time.perf_counter()-phase_starts[tag]
 log(f'{tag} {n}/{total} elapsed={elapsed:.1f}s ETA={elapsed/n*(total-n):.1f}s {detail}')
 save('status.json',dict(status='running',phase=tag,done=n,total=total,eta_seconds=elapsed/n*(total-n)))
source=(W/'scripts/train_scale_recall_v5.py').read_text(encoding='utf-8')
tree=ast.parse(source)
for node in tree.body:
 if isinstance(node,ast.FunctionDef) and node.name in ['get_tensor','pos','infer_view','evaluate']:
  code=ast.get_source_segment(source,node)
  code=code.replace('max_det=1000','max_det=2000').replace('keep[:1000]','keep[:2000]')
  exec(compile(code,'reused_v5_functions','exec'),globals())
a=SimpleNamespace(imgsz=960,tile=1024,stride=768)
root=W/'data/Vistas/v2_selected/training'
raw=read(root/'v2.0/panoptic/panoptic_2020.json');imeta={x['id']:x for x in raw['images']}
base=W/'runs/vistas_scale_v5_prompt_full';manifest=read(base/'manifest.json')
dev=manifest['dev'];cats=manifest['categories'];ns=8;records=read(base/'ground_truth.json')
torch.set_num_threads(4);torch.manual_seed(17);torch.cuda.set_per_process_memory_fraction(.6)
save('parameters.json',dict(training=False,input=960,tile=1024,stride=768,conf=.001,nms=.7,per_view_max_det=2000,merged_max_det=2000,batch=1,precision='FP32',memory_fraction=.6,source_sha256=hashlib.sha256(source.encode()).hexdigest(),models={'A':'prompt_full epoch30','B':'full_mixed epoch5'}))
try:
 for tag,folder,ep in [('A2000','vistas_scale_v5_prompt_full',30),('B2000','vistas_scale_v5_full_mixed',5)]:
  if (run/(tag+'_predictions.json')).exists():raise RuntimeError('Existing output: '+tag)
  log('Loading '+tag)
  yolo=YOLOWorld(str(W/'weights/YOLOWorld/yolov8s-worldv2.pt'));yolo.set_classes(manifest['prompts'])
  m=yolo.model;m.clip_model=None;m.to('cuda').eval()
  initial=m.txt_feats.detach().clone();novel=initial[:,ns:].clone()
  path=W/'runs'/folder/f'ckpt_epoch_{ep}.pt';ck=torch.load(path,map_location='cpu',weights_only=False)
  if 'model_state' in ck:m.load_state_dict(ck['model_state'],strict=True)
  learn=ck['seen_embeddings'].to('cuda');head=m.model[-1]
  evaluate(tag)
  del m,yolo,ck,learn,initial,novel,head
  torch.cuda.empty_cache()
 save('status.json',dict(status='completed'))
 log('COMPLETED both inference runs')
except Exception:
 save('status.json',dict(status='failed',traceback=traceback.format_exc()));raise
