import runpy,contextlib,io,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
with contextlib.redirect_stdout(io.StringIO()):d=runpy.run_path(str(Path(__file__).with_name('complement_v5.py')))
out=Path(__file__).parent/'single2000_v5_results'
gt=d['gt'];truth=d['truth'];edges=d['edges'];models=[]
for tag in ['A2000','B2000']:
 p=defaultdict(list)
 for row in json.loads((out/(tag+'_predictions.json')).read_text()):p[row['image_id']].append(row)
 for rows in p.values():rows.sort(key=lambda r:-r['score'])
 models.append(p)
assert json.loads((out/'dev_coco.json').read_text())==gt
results={}
for name,aa,bb in [('A1000',1000,0),('B1000',0,1000),('A2000',2000,0),('B2000',0,2000),('A1000+B1000',1000,1000)]:
 counts=np.zeros(13,int);den=np.zeros(13,int);size=np.zeros((3,2),int);nums=[]
 for im in gt['images']:
  i=im['id'];gg=truth[i];pp=models[0][i][:aa]+models[1][i][:bb];nums.append(len(pp))
  hit=maximum_bipartite_matching(csr_matrix(edges(gg,pp)),perm_type='column')>=0
  for g,h in zip(gg,hit):
   c=g['category_id'];counts[c]+=int(h);den[c]+=1
   w,he=g['bbox'][2:];b=np.searchsorted([1024,9216],w*he,side='right');size[b]+=[int(h),1]
 r=counts/den
 results[name]=dict(matched=int(counts.sum()),micro=float(counts.sum()/den.sum()),macro=float(r.mean()),seen=float(r[:8].mean()),novel=float(r[8:].mean()),per_class=counts.tolist(),sizes=[dict(matched=int(x),gt=int(y),recall=float(x/y)) for x,y in size],mean_candidates=float(np.mean(nums)))
# Consistency check against saved max1000 predictions.
checks={}
for tag,old in [('A1000',d['results']['A_K1000']),('B1000',d['results']['B_K1000'])]:checks[tag]={'previous_matched':old['matched'],'current_matched':results[tag]['matched'],'previous_class_counts':old['per_class'],'current_class_counts':results[tag]['per_class']}
(out/'comparison.json').write_text(json.dumps(dict(results=results,consistency=checks),indent=2),encoding='utf-8')
lines=['# 单模型2000候选对照（2026-11-19）','','56图844GT；A提示全图epoch30，B全参数混合epoch5。仅推理，无训练。','类别无关IoU≥0.5、全局一对一匹配后分组；小/中/大按原始框面积<32²、32²–96²、≥96²。不是COCO AR。','','|方案|匹配数|微召回|宏召回|未见宏召回|小|中|大|平均候选|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for name,r in results.items():lines.append('|'+name+'|'+str(r['matched'])+'|'+ '|'.join(f'{v:.2%}' for v in [r['micro'],r['macro'],r['novel']]+[s['recall'] for s in r['sizes']])+f"|{r['mean_candidates']:.1f}|")
lines+=['','## 参数','```json',(out/'parameters.json').read_text(),'```','','## 1000框复现检查','```json',json.dumps(checks,indent=2),'```','训练权重和配额曾参考此开发集，结果仍需独立验证。未做跨模型去重。']
(out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(results,indent=2))
