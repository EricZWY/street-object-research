import zipfile,json,time,collections,hashlib
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
base=Path(r'E:\CodexWorkspace\StreetObject_DataPlan'); out=base/'reports/sues_pilot_20261119';out.mkdir(exist_ok=True,parents=True)
log=open(out/'run.log','w',encoding='utf8')
def say(s):
 print(s,flush=True);log.write(s+'\n');log.flush()
def save(n,x): (out/n).write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf8')
cv2.setNumThreads(4);cv2.setRNGSeed(17);start=time.time()
root=base/'data/SUES-200-512x512'
z=zipfile.ZipFile(base/'data/SUES-200-512x512-V2.zip'); dims=collections.Counter();groups=collections.Counter();exif=0
for i,info in enumerate(z.infolist()):
 p=(base/'data'/info.filename).resolve();assert p.is_relative_to((base/'data').resolve())
 if info.is_dir():p.mkdir(parents=True,exist_ok=True);continue
 data=z.read(info);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
 im=cv2.imdecode(np.frombuffer(data,np.uint8),1);assert im is not None,info.filename;dims[str(im.shape)]+=1
 groups['/'.join(info.filename.split('/')[1:-1])]+=1
 if i%4000==0:say(f'Extract/CRC/decode {i}/{len(z.infolist())} elapsed {time.time()-start:.0f}s')
save('audit.json',dict(images=sum(dims.values()),dimensions=dims,groups=groups,crc='all passed',extra_files=[n for n in z.namelist() if not n.endswith(('.jpg','.png','/'))]))
scenes=[f'{i:04}' for i in range(1,201,20)];heights=[150,200,250,300]
params=dict(scenes=scenes,heights=heights,frame='0.jpg',gallery=200,seed=17,threads=4,device='cpu',training_epochs=0,SIFT_features=1500,ratio=.75,ransac_threshold=5.0)
save('parameters.json',params)
canvas=Image.new('RGB',(5*256,10*280),'white');d=ImageDraw.Draw(canvas)
for row,s in enumerate(scenes):
 for col,p in enumerate([root/'satellite-view'/s/'0.png']+[root/'drone_view_512'/s/str(h)/'0.jpg' for h in heights]):
  im=Image.open(p);exif+=bool(im.getexif());canvas.paste(im.resize((256,256)),(col*256,row*280));d.text((col*256,row*280+256),f'{s} '+('sat' if col==0 else str(heights[col-1])),fill='black')
canvas.save(out/'overview.jpg');save('sample_metadata.json',dict(sample_images=50,images_with_exif=exif))
for name,extractor,norm in [('SIFT',cv2.SIFT_create(nfeatures=1500),cv2.NORM_L2),('ORB',cv2.ORB_create(nfeatures=1500),cv2.NORM_HAMMING)]:
 def feat(p): return extractor.detectAndCompute(cv2.imread(str(p),0),None)
 gallery=[feat(root/'satellite-view'/f'{i:04}'/'0.png') for i in range(1,201)]
 matcher=cv2.BFMatcher(norm);rows=[]
 for s in scenes:
  for h in heights:
   kp,des=feat(root/'drone_view_512'/s/str(h)/'0.jpg');scores=[];correct=None
   for idx,(kg,dg) in enumerate(gallery):
    good=[] if des is None or dg is None else [a for pair in matcher.knnMatch(des,dg,k=2) if len(pair)==2 for a,b in [pair] if a.distance<.75*b.distance]
    mask=None;H=None
    if len(good)>=4:H,mask=cv2.findHomography(np.float32([kp[m.queryIdx].pt for m in good]),np.float32([kg[m.trainIdx].pt for m in good]),cv2.RANSAC,5)
    count=int(mask.sum()) if mask is not None else 0;scores.append(count)
    if idx==int(s)-1:correct=dict(ratio_matches=len(good),inliers=count)
   target=scores[int(s)-1];rank_worst=sum(v>=target for v in scores);rank_best=1+sum(v>target for v in scores)
   rows.append(dict(scene=s,height=h,correct=correct,rank_best=rank_best,rank_worst=rank_worst,top_scene=f'{np.argmax(scores)+1:04}',scores=scores))
   say(f'{name} {len(rows)}/40 scene={s} height={h} rank={rank_best}..{rank_worst} true_inliers={target}')
 save(name+'_results.json',rows)
 summary={str(h):dict(n=10,recall1_conservative=sum(r['rank_worst']<=1 for r in rows if r['height']==h)/10,recall5_conservative=sum(r['rank_worst']<=5 for r in rows if r['height']==h)/10,median_true_inliers=float(np.median([r['correct']['inliers'] for r in rows if r['height']==h]))) for h in heights}
 save(name+'_summary.json',summary)
say('COMPLETE elapsed %.1fs'%(time.time()-start))
