"""Build immutable S12 PNG inputs locally from original Vistas images."""
import json, math, shutil, hashlib
from pathlib import Path
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 out=ROOT/'data'
 if out.exists():raise RuntimeError('data exists; do not overwrite')
 out.mkdir();(out/'images').mkdir()
 w=Path('E:/CodexWorkspace/StreetObject_DataPlan');src=w/'data/Vistas/v2_selected/training'
 meta={r['id']:r for r in read(src/'v2.0/panoptic/panoptic_2020.json')['images']}
 dev=read(w/'runs/vistas_scale_v5_prompt_full/manifest.json')['dev']
 rows=[r for r in read(ROOT.parent/'vlm_facility_pilot_v1/data/manifest.json') if r['split']=='S12']
 for r in rows:
  image=Image.open(src/'images'/meta[dev[r['image_id']]]['file_name']).convert('RGB');W,H=image.size
  x,y,bw,bh=r['bbox'];cx=x+bw/2;cy=y+bh/2
  crop=image.crop(r['crop_box']);paths={}
  for mode in ['crop','2x','256']:
   if mode=='crop':im=crop
   else:
    cw,ch=(2*bw,2*bh) if mode=='2x' else (max(256,bw),max(256,bh))
    box=[max(0,math.floor(cx-cw/2)),max(0,math.floor(cy-ch/2)),min(W,math.ceil(cx+cw/2)),min(H,math.ceil(cy+ch/2))]
    im=image.crop(box);draw=ImageDraw.Draw(im);a,b=math.floor(x-box[0]),math.floor(y-box[1]);c,d=math.ceil(x+bw-box[0]),math.ceil(y+bh-box[1])
    # Single-pixel corner marks strictly outside the target bounding box.
    for px,py,sx,sy in [(a-2,b-2,-1,-1),(c+2,b-2,1,-1),(a-2,d+2,-1,1),(c+2,d+2,1,1)]:
     draw.line([(px+sx*4,py),(px,py),(px,py+sy*4)],fill='red',width=1)
    r['context_box_'+mode]=box
    r['context_clipped_'+mode]=box[0]==0 or box[1]==0 or box[2]==W or box[3]==H
   p=out/'images'/f"{r['id']}_{mode}.png";im.save(p);paths[mode]={'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p),'size':list(im.size)}
  r['inputs']=paths
 (out/'manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
 shutil.copy2(ROOT.parent/'vlm_facility_pilot_v1/data/ground_truth.json',out/'ground_truth.json')
 print('Prepared',len(rows),'candidates,',len(rows)*3,'PNGs')
if __name__=='__main__':main()
