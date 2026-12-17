"""Deterministic, purposefully stratified sampling; NOT a prevalence estimate."""
import json,random,math,html
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from PIL import Image,ImageDraw
from common import *

W=Path(r'E:\CodexWorkspace\StreetObject_DataPlan')
data=ROOT/'data';data.mkdir(exist_ok=False);(data/'images').mkdir()
run=W/'runs/vistas_scale_v5_prompt_full';gt=read(run/'dev_coco.json');manifest=read(run/'manifest.json')
raw=read(W/'data/Vistas/v2_selected/training/v2.0/panoptic/panoptic_2020.json');meta={x['id']:x for x in raw['images']}
truth=defaultdict(list)
for g in gt['annotations']:truth[g['image_id']].append(g)
predfiles=[run/'tuned_predictions.json',W/'runs/vistas_scale_v5_full_mixed/epoch_5_predictions.json']
pool=[]
for source,f in zip(['A','B'],predfiles):
 by=defaultdict(list)
 for p in read(f):
  if p['score']>=.001:by[p['image_id']].append(p)
 for i,pp in by.items():
  gg=truth[i];gb=np.array([g['bbox'] for g in gg],float);ga=gb[:,2:].prod(1);gb[:,2:]+=gb[:,:2]
  for rank,p in enumerate(sorted(pp,key=lambda p:-p['score'])[:1000]):
   x,y,w,h=p['bbox'];inter=np.maximum(0,np.minimum(gb[:,2:],[x+w,y+h])-np.maximum(gb[:,:2],[x,y])).prod(1);ious=inter/(ga+w*h-inter+1e-9);j=int(ious.argmax());g=gg[j]
   pool.append(dict(id=f"im{i:02d}_{source}_{rank:04d}",image_id=i,source=source,rank=rank,score=p['score'],detector_class=p['category_id'],bbox=p['bbox'],matched_gt=g['id'] if ious[j]>=.5 else None,gt_class=g['category_id'] if ious[j]>=.5 else None,max_iou=float(ious[j]),size=size_bin(g['bbox'] if ious[j]>=.5 else p['bbox']),multi_class_overlap=len({gg[z]['category_id'] for z in np.where(ious>=.5)[0]})>1))
# Reserve S0 images for development; all S3 images disjoint from S1/S2.
smoke=read(ROOT.parent/'vlm_pilot_20261123/samples.json');smokeids={manifest['dev'].index(r['source_image']) for r in smoke}
imgids=list(range(56));rng=random.Random(17);best=None
for attempt in range(300):
 rng.shuffle(imgids);devset=set(imgids[:28])|smokeids;hold=set(imgids)-devset
 counts=[[sum(g['category_id']==c for i in ss for g in truth[i]) for c in range(13)] for ss in [devset,hold]]
 score=(min(counts[0]),min(counts[1]),sum(min(v,10) for v in counts[1]))
 if best is None or score>best[0]:best=(score,devset.copy(),hold.copy())
devset,hold=best[1:]
def sample(ss,npos,nneg,seed):
 rng=random.Random(seed);positive=[p for p in pool if p['image_id'] in ss and p['matched_gt'] is not None];rng.shuffle(positive)
 selected=[];used=set();gtuse=Counter();strata=Counter()
 # First sweep balances class x size; further sweeps prioritize rare GT and source.
 for c in range(13):
  for size in ['small','medium','large']:
   opts=[p for p in positive if p['gt_class']==c and p['size']==size and not gtuse[p['matched_gt']]]
   if opts:
    p=opts[0];selected.append(p);used.add(p['id']);gtuse[p['matched_gt']]+=1;strata[(c,size,p['source'])]+=1
 while len(selected)<npos:
  opts=[p for p in positive if p['id'] not in used]
  p=min(opts,key=lambda p:(sum(x['gt_class']==p['gt_class'] for x in selected),gtuse[p['matched_gt']],strata[(p['gt_class'],p['size'],p['source'])]))
  selected.append(p);used.add(p['id']);gtuse[p['matched_gt']]+=1;strata[(p['gt_class'],p['size'],p['source'])]+=1
 neg=[p for p in pool if p['image_id'] in ss and p['max_iou']<.1 and p['bbox'][2]>=4 and p['bbox'][3]>=4];rng.shuffle(neg)
 # Distribute unknown-overlap candidates across source and confidence rank; these are NOT background labels.
 groups=defaultdict(list)
 for p in neg:groups[(p['source'],p['rank']//250)].append(p)
 for j in range(nneg):
  key=sorted(groups)[j%len(groups)];selected.append(groups[key].pop())
 return selected
s1=sample(devset,39,13,17);s3=sample(hold,234,66,23)
assert not ({p['image_id'] for p in s1}&{p['image_id'] for p in s3})
rows=[];reviews=[]
for split,items in [('S12',s1),('S3',s3)]:
 for p in items:
  p=dict(p,split=split);i=p['image_id'];key=manifest['dev'][i];im=Image.open(W/'data/Vistas/v2_selected/training/images'/meta[key]['file_name']).convert('RGB')
  x,y,w,h=p['bbox'];box=[max(0,math.floor(x)),max(0,math.floor(y)),min(im.width,math.ceil(x+w)),min(im.height,math.ceil(y+h))]
  ctx=[max(0,math.floor(x-w/2)),max(0,math.floor(y-h/2)),min(im.width,math.ceil(x+1.5*w)),min(im.height,math.ceil(y+1.5*h))]
  crop=im.crop(box);context=im.crop(ctx);draw=ImageDraw.Draw(context);draw.rectangle((box[0]-ctx[0],box[1]-ctx[1],box[2]-ctx[0]-1,box[3]-ctx[1]-1),outline='red',width=2)
  p.update(crop=f"images/{p['id']}_crop.jpg",context=f"images/{p['id']}_context.jpg",crop_box=box,context_box=ctx,image_width=im.width,image_height=im.height,gt_label=LABELS[p['gt_class']] if p['gt_class'] is not None else None)
  crop.save(data/p['crop'],quality=95);context.save(data/p['context'],quality=95)
  p['crop_sha256']=sha(data/p['crop']);p['context_sha256']=sha(data/p['context']);rows.append(p)
  reviews.append(dict(id=p['id'],reviewed=False,label=p['gt_label'] or 'unreviewed',kind='object' if p['gt_label'] else 'unreviewed',note='GT match suggestion only; verify visible target' if p['gt_label'] else 'No overlap with selected 13-class GT is NOT evidence of background'))
write(data/'manifest.json',rows);write(data/'review_labels.json',reviews)
write(data/'ground_truth.json',gt)
write(data/'provenance.json',dict(seed=17,predictions={str(p):sha(p) for p in predfiles},gt_sha256=sha(run/'dev_coco.json'),development_images=sorted(devset),evaluation_images=sorted(hold),sampling='Deterministic purposive class/size/source balancing. Inclusion probabilities not defined; no population-prevalence claim. No suppression of detector candidates; selecting samples is not pre-VLM deduplication.',counts={s:dict(Counter(p['gt_label'] or 'needs_review' for p in rows if p['split']==s)) for s in ['S12','S3']}))
print(json.dumps(read(data/'provenance.json')['counts'],indent=2))
