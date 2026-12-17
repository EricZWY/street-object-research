import json, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

W=Path(r'E:\CodexWorkspace\StreetObject_DataPlan\runs')
OUT=Path(__file__).parent/'complement_v5_results'
OUT.mkdir(exist_ok=True)
paths=[W/'vistas_scale_v5_prompt_full', W/'vistas_scale_v5_full_mixed']
gt=json.loads((paths[0]/'dev_coco.json').read_text())
assert gt==json.loads((paths[1]/'dev_coco.json').read_text())
files=[paths[0]/'tuned_predictions.json',paths[1]/'epoch_5_predictions.json']
pred=[]
for f in files:
 d=defaultdict(list)
 for p in json.loads(f.read_text()):
  if p['score']>=.001:d[p['image_id']].append(p)
 for k in d:d[k].sort(key=lambda p:-p['score'])
 pred.append(d)
truth=defaultdict(list)
for g in gt['annotations']:truth[g['image_id']].append(g)
def edges(gg,pp):
 a=np.array([g['bbox'] for g in gg],float).reshape(-1,4);b=np.array([p['bbox'] for p in pp],float).reshape(-1,4)
 aa=a[:,2:].prod(1);bb=b[:,2:].prod(1);a[:,2:]+=a[:,:2];b[:,2:]+=b[:,:2]
 inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
 return inter/(aa[:,None]+bb[None,:]-inter+1e-9)>=.5
def evaluate(na,nb):
 counts=np.zeros(13,int);den=np.zeros(13,int);num=[]
 for im in gt['images']:
  i=im['id'];gg=truth[i];pp=pred[0][i][:na]+pred[1][i][:nb];num.append(len(pp));e=edges(gg,pp)
  hit=maximum_bipartite_matching(csr_matrix(e),perm_type='column')>=0 if len(pp) else np.zeros(len(gg),bool)
  for g,h in zip(gg,hit):den[g['category_id']]+=1;counts[g['category_id']]+=int(h)
 r=counts/den
 return dict(matched=int(counts.sum()),micro=float(counts.sum()/den.sum()),macro=float(r.mean()),seen=float(r[:8].mean()),novel=float(r[8:].mean()),per_class=counts.tolist(),mean_candidates=float(np.mean(num)))
results={}
for k in [100,300,1000]:
 for label,na,nb in [('A',k,0),('B',0,k),('mix50',k//2,k-k//2),('mix75A',k*3//4,k-k*3//4),('mix25A',k//4,k-k//4)]:results[f'{label}_K{k}']=evaluate(na,nb)
results['union_1000_each']=evaluate(1000,1000)
# Geometric coverage has no matching tie ambiguity; report separately from one-to-one recall.
overlap=np.zeros((13,4),int)
for im in gt['images']:
 i=im['id'];gg=truth[i];a=edges(gg,pred[0][i][:1000]).any(1);b=edges(gg,pred[1][i][:1000]).any(1)
 for g,x,y in zip(gg,a,b):overlap[g['category_id'],0 if x and y else 1 if x else 2 if y else 3]+=1
payload=dict(sources={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},categories=gt['categories'],results=results,geometric_overlap_columns=['both','A_only','B_only','neither'],geometric_overlap=overlap.tolist(),note='IoU .5 score .001; no cross-model NMS. Fixed source quotas, unused quota not refilled. Geometric overlap permits one candidate to cover multiple GT; main metrics use maximum one-to-one matching. Single dev set; exploratory ratios, no independent test.')
(OUT/'results.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
lines=['# 双模型候选互补实验（2026-11-19）','','A：提示微调全图第30轮；B：全参数混合第5轮。56图、844 GT。类别无关 IoU≥0.5，一对一最大匹配；不进行跨模型去重。','','|方案|匹配数|宏召回|微召回|已见|未见|平均候选|','|---|---:|---:|---:|---:|---:|---:|']
for n,r in results.items():
 lines.append(f"|{n}|{r['matched']}|{r['macro']:.2%}|{r['micro']:.2%}|{r['seen']:.2%}|{r['novel']:.2%}|{r['mean_candidates']:.1f}|")
lines+=['','几何覆盖交集（非一对一召回）：'+str(overlap.sum(0).tolist()),'顺序为双方覆盖、仅A、仅B、双方均无IoU合格框。','固定分源配额，不比较两个模型的原始置信度；候选不足不回填。配额探索和第5轮选择使用同一开发集，须独立验证。']
(OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
print('class counts A,B,union',results['A_K1000']['per_class'],results['B_K1000']['per_class'],results['union_1000_each']['per_class'])
