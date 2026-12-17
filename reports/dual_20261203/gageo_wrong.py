import sys,json,time
from pathlib import Path
import numpy as np,torch,yaml
from PIL import Image,ImageDraw
from torchvision.transforms.functional import to_tensor
o=Path(__file__).parent;b=o.parents[1];repo=b/'external/GAGeo';sys.path[:0]=[str(repo),str(b/'external/gageo_deps')]
import evaluate_cmaloc as ev
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.65)
p=b/'weights/GAGeo/mp_rank_00_model_states.pt';cfg=yaml.safe_load((repo/'configs/default.yaml').read_text());print('loading checkpoint',flush=True)
# mmap keeps checkpoint pages on disk until copied.
torch.serialization.add_safe_globals([set]);ck=torch.load(p,weights_only=True,mmap=True,map_location='cpu');state,_=ev.remap_legacy_mask_head_keys(ev.extract_state_dict(ck))
net=ev.build_model_from_cfg(cfg,torch.device('cpu'));incompatible=net.load_state_dict(state,strict=False);print('missing',incompatible.missing_keys[:12],len(incompatible.missing_keys),'unexpected',len(incompatible.unexpected_keys),flush=True)
missing=set(incompatible.missing_keys)&set(dict(net.named_parameters()));assert not missing, list(missing)[:8]
del state,ck
net=net.half().cuda().eval();r=b/'data/SUES-200-512x512';labels=json.loads((o/'labels_before_inference.json').read_text());rows=[]
def tensor(path):return to_tensor(Image.open(path).convert('RGB').resize((518,518),Image.Resampling.BILINEAR))[None].cuda().half()
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
 for scene,(pt,box) in labels.items():
  s=int(scene);other=list(labels)[(list(labels).index(scene)+1)%len(labels)];pt=labels[other][0];q=tensor(r/'drone_view_512'/f'{int(other):04}'/'150/0.jpg');sat=tensor(r/'satellite-view'/f'{s:04}'/'0.png')
  out=net(front_view=q,satellite_view=sat,points=(torch.tensor(pt,device='cuda').reshape(1,1,2).float()*518/256,torch.ones(1,1,device='cuda')),boxes=None,masks=None,mono_mask=None,sat_mask=None)
  boxes=out['pred_boxes'][0];idx=out['bbox_scores'][0].argmax() if len(boxes)>1 else 0;cx,cy,w,h=boxes[idx].float().cpu().numpy()*256;a=np.clip([cx-w/2,cy-h/2,cx+w/2,cy+h/2],0,256);assert np.isfinite(a).all();c=np.array(box);i=np.maximum(0,np.minimum(a[2:],c[2:])-np.maximum(a[:2],c[:2])).prod();iou=i/(np.prod(a[2:]-a[:2])+np.prod(c[2:]-c[:2])-i);rows.append(dict(scene=s,box=a.tolist(),iou=float(iou)));print(s,iou,flush=True)
(o/'gageo_wrong.json').write_text(json.dumps(rows,indent=2));print('COMPLETE',torch.cuda.max_memory_allocated()/2**20)
