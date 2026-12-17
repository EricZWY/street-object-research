import json,torch,clip
from pathlib import Path
from PIL import Image
o=Path(__file__).parent;r=o.parents[1]/'data/SUES-200-512x512';torch.cuda.set_per_process_memory_fraction(.6);torch.set_num_threads(4);model,prep=clip.load('ViT-B/32',device='cuda');ids=list(map(int,json.loads((o/'labels_before_inference.json').read_text())))
@torch.inference_mode()
def embed(path):
 return torch.nn.functional.normalize(model.encode_image(prep(Image.open(path).convert('RGB'))[None].cuda()).float()).cpu()
gallery=torch.cat([embed(r/'satellite-view'/f'{s:04}'/'0.png') for s in range(1,201)]);boxes=json.loads((o/'building_results.json').read_text());rows=[]
for s in ids:
 scores=embed(r/'drone_view_512'/f'{s:04}'/'150/0.jpg')@gallery.T;rank=int((scores>=scores[0,s-1]).sum());iou=next(x['iou'] for x in boxes if x['scene']==s and x['mode']=='point');rows.append(dict(scene=s,rank=rank,localization_iou=iou,top1_system_success=rank==1 and iou>.5))
(o/'clip_pipeline.json').write_text(json.dumps(rows,indent=2));print(rows)
