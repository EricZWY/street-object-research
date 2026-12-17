import json,hashlib,random,shutil,math
from pathlib import Path
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parent;O=R/'vlm_facility_v3';O.mkdir(exist_ok=True)
S=Path('E:/CodexWorkspace/StreetObject_DataPlan/data/Vistas/v2_selected/training')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
raw=read(S/'v2.0/panoptic/panoptic_2020.json');meta={i['id']:i for i in raw['images']};ids=[81,70,99,69,72,67,84,80,68,65,71,66,78];mapping={cid:f'C{i+1:02}' for i,cid in enumerate(ids)};mapping[103]='N'
old=set(read(Path('E:/CodexWorkspace/StreetObject_DataPlan/runs/vistas_scale_v5_prompt_full/manifest.json'))['dev'])
pool={}
for a in raw['annotations']:
 if a['image_id'] in old or not (S/'images'/meta[a['image_id']]['file_name']).exists():continue
 split='validation' if int(hashlib.sha256(a['image_id'].encode()).hexdigest()[:8],16)%5==0 else 'development'
 for seg in a['segments_info']:
  if seg['category_id'] not in mapping or seg.get('iscrowd') or min(seg['bbox'][2:])<2:continue
  code=mapping[seg['category_id']];area=seg['bbox'][2]*seg['bbox'][3];size='small' if area<1024 else 'medium' if area<9216 else 'large'
  pool.setdefault((split,code,size),[]).append(dict(id=a['image_id']+'_'+str(seg['id']),image_id=a['image_id'],bbox=seg['bbox'],physical_code=code,size=size,split=split,source_category_id=seg['category_id'],visibility='pending',eligibility_review='pending'))
selected=[];rng=random.Random(251125)
for split in ['development','validation']:
 for code in list(mapping.values()):
  used=set()
  for size in ['small','medium','large']:
   candidates=pool.get((split,code,size),[]);rng.shuffle(candidates);n=0
   for row in candidates:
    if row['image_id'] in used:continue
    selected.append(row);used.add(row['image_id']);n+=1
    if n==10:break
data=O/'data';data.mkdir(exist_ok=True);(data/'images').mkdir(exist_ok=True)
for j,r in enumerate(selected):
 im=Image.open(S/'images'/meta[r['image_id']]['file_name']).convert('RGB');x,y,w,h=r['bbox'];W,H=im.size;r['inputs']={};r['gt_label']=r['physical_code'];r['matched_gt']=j;r['split_original']=r['split']
 for kind,box in [('crop',[x,y,x+w,y+h]),('2x',[max(0,x-w/2),max(0,y-h/2),min(W,x+1.5*w),min(H,y+1.5*h)])]:
  box=list(map(int,box));img=im.crop(box)
  if kind=='2x':
   d=ImageDraw.Draw(img);a,b=x-box[0],y-box[1];c,e=a+w,b+h
   for px,py,sx,sy in [(a-2,b-2,-1,-1),(c+2,b-2,1,-1),(a-2,e+2,-1,1),(c+2,e+2,1,1)]:d.line([(px+sx*4,py),(px,py),(px,py+sy*4)],fill='red')
  p=data/'images'/f'{r["id"]}_{kind}.png';img.save(p);r['inputs'][kind]=dict(path='data/images/'+p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),size=list(img.size))
write(data/'manifest.json',selected);write(data/'ground_truth.json',dict(annotations=[dict(id=i,image_id=r['image_id'],bbox=r['bbox'],category_id=ids.index(r['source_category_id']) if r['source_category_id'] in ids else 13) for i,r in enumerate(selected)]))
write(O/'review_template.json',[{k:r[k] for k in ['id','split','physical_code','visibility','eligibility_review']} for r in selected])
write(O/'split_summary.json',{split:{code:{size:sum(r['split']==split and r['physical_code']==code and r['size']==size for r in selected) for size in ['small','medium','large']} for code in mapping.values()} for split in ['development','validation']})
# Each condition is an isolated package so prompts and choices cannot drift on resume.
vocab=read(R/'vlm_facility_v2/vocabulary.json')
runner=(R/'vlm_facility_v2/run_experiment.py').read_text(encoding='utf8')
runner=runner.replace("if group!='E0':return rows","if group!='E0':return rows")
for split in ['development','validation']:
 for condition in ['all','hidden']:
  p=O/(split+'_'+condition);p.mkdir(exist_ok=True);shutil.copytree(data,p/'data',dirs_exist_ok=True)
  write(p/'data/manifest.json',[r for r in selected if r['split']==split]);write(p/'labels_v2_provisional.json',[])
  v=dict(vocab);v['classes']=[c for c in vocab['classes'] if condition=='all' or c['id'] not in ['C04','C09','C12']];v['allowed_ids']=[c['id'] for c in v['classes']]+['U_OUT','U_UNCLEAR','N'];write(p/'vocabulary.json',v)
  contract='''import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def vocabulary():return json.loads((ROOT/'vocabulary.json').read_text(encoding='utf8'))
def allowed_completions():return [json.dumps({'prediction_id':c},separators=(',',':')) for c in vocabulary()['allowed_ids']]
def prompt():return 'Classify the designated target in image 1; image 2 gives marked context. Dictionary: '+json.dumps(vocabulary()['classes'],ensure_ascii=False)+' Choose a C code only with visual support. U_OUT: clearly a street facility but none of the dictionary classes applies. U_UNCLEAR: insufficient evidence to identify the designated object or determine eligibility. N: clearly a non-research target such as an ordinary car, person, animal or vegetation; do not reject an attached fixture or an overlapping facility. No dictionary match is NOT evidence for N. Output only one JSON field prediction_id. Allowed: '+','.join(vocabulary()['allowed_ids'])
def disposition(raw):
 try:
  pairs=json.loads(raw,object_pairs_hook=lambda p:p);code=pairs[0][1];valid=len(pairs)==1 and pairs[0][0]=='prediction_id' and code in vocabulary()['allowed_ids']
 except Exception:code=None;valid=False
 return dict(format_valid=valid,prediction_id=code if valid else None,action='reject' if valid and code=='N' else 'review' if not valid or code.startswith('U_') else 'keep',retained=not(valid and code=='N'))
'''
  (p/'contract.py').write_text(contract,encoding='utf8');(p/'run_experiment.py').write_text(runner,encoding='utf8')
print('Prepared',len(selected),'unique instances',len(set(r['image_id'] for r in selected)),'images')
