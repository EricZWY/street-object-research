import json,hashlib,shutil,time
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone,timedelta
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
W=Path(r'E:\CodexWorkspace\StreetObject_DataPlan');O=Path('reports/detection_round1');O.mkdir(parents=True,exist_ok=False)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
matrix=read(W/'reports/vistas_scale_recall_v5/summary.json');assert matrix['complete']
results={};configs={};sources={};visualrule=None
for mode in ['prompt_full','prompt_mixed','full_full','full_mixed']:
 name='vistas_scale_v5_'+mode;p=W/'runs'/name
 assert (W/'runs/console_logs'/f'{name}.exit.txt').read_text().strip()=='0'
 assert read(p/'status.json')['status']=='completed'
 gt=read(p/'dev_coco.json');assert len(gt['images'])==56 and len(gt['annotations'])==844
 if results:assert gt==reference
 reference=gt;pred=read(p/'tuned_predictions.json');old=read(p/'tuned_summary.json');configs[mode]=read(p/'resolved_parameters.json')
 sources[mode]={str(p/f):hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ['dev_coco.json','tuned_predictions.json','tuned_summary.json']}
 by=defaultdict(list);truth=defaultdict(list)
 for r in pred:
  if r['score']>=.001:by[r['image_id']].append(r)
 for r in gt['annotations']:truth[r['image_id']].append(r)
 rows={}
 for K in [100,300,1000]:
  for aware in [False,True]:
   count=np.zeros(13,int);den=np.zeros(13,int);sizes=np.zeros((4,2),int);nums=[]
   for im in gt['images']:
    gg=truth[im['id']];pp=sorted(by[im['id']],key=lambda x:-x['score'])[:K];nums.append(len(pp))
    a=np.array([r['bbox'] for r in gg],float).reshape(-1,4);b=np.array([r['bbox'] for r in pp],float).reshape(-1,4)
    short=a[:,2:].min(1)*960/max(im['width'],im['height']);aa=a[:,2:].prod(1);bb=b[:,2:].prod(1);a[:,2:]+=a[:,:2];b[:,2:]+=b[:,:2]
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    e=inter/(aa[:,None]+bb[None,:]-inter+1e-9)>=.5
    if aware:e &= np.array([r['category_id'] for r in gg])[:,None]==np.array([r['category_id'] for r in pp])[None,:]
    hit=maximum_bipartite_matching(csr_matrix(e),perm_type='column')>=0
    for g,h,s in zip(gg,hit,short):
     c=g['category_id'];den[c]+=1;count[c]+=int(h);sizes[np.searchsorted([8,16,32],s,side='right')]+=[int(h),1]
   r=count/den;key=f'{"class" if aware else "proposal"}_R50_K{K}'
   rows[key]=dict(matched=int(count.sum()),gt=int(den.sum()),micro=float(count.sum()/den.sum()),macro=float(r.mean()),seen_macro=float(r[:8].mean()),novel_macro=float(r[8:].mean()),seen_micro=float(count[:8].sum()/den[:8].sum()),novel_micro=float(count[8:].sum()/den[8:].sum()),seen_gt=int(den[:8].sum()),novel_gt=int(den[8:].sum()),class_counts=count.tolist(),class_gt=den.tolist(),mean_candidates=float(np.mean(nums)),size_bins=[dict(matched=int(x),gt=int(y),recall=float(x/y) if y else None) for x,y in sizes])
   assert count.tolist()==old['recall'][key+'_s0.001']['per_class_matched']
  print(mode,K,rows[f'proposal_R50_K{K}']['micro'],flush=True)
 rows['AP50']=old['AP50'];rows['seen_AP50']=old['seen_AP50'];rows['novel_AP50']=old['novel_AP50'];results[mode]=rows
 selection=read(p/'visual_samples/selection_local.json')
 assert len(selection['full_image_indices'])==4 and len(selection['crops'])==13
 if visualrule is not None:assert selection==visualrule
 visualrule=selection
 shutil.copytree(p/'visual_samples',O/'visual_samples'/mode)
meta=dict(images=56,gt=844,iou=.5,conf=.001,nms_iou=.7,budgets=[100,300,1000],short_side='min(width,height)*960/max(image_width,image_height)',bins=['<8','[8,16)','[16,32)','>=32'],matching='maximum bipartite one-to-one; all GT jointly matched before stratification; tie assignments can affect subgroups',new_training=0,new_inference=0,gpu_seconds=0,exit_code=0,output_root=str(O.resolve()),source_root=str(W),visuals='reused fixed 4-image montage and 13 class crops per model; display threshold .1 differs from evaluation .001',command='D:/Anaconda/envs/pytorch/python.exe -B detection_round1.py')
(O/'summary.json').write_text(json.dumps(dict(config=meta,results=results,sources=sources,full_parameters=configs),ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 检测线第一轮：v5同条件召回分析','','|关键参数|值|','|---|---|','|开发集|56图，844 GT；已见8类，未见5类|','|训练参照|四组均30epoch，548图，batch1；本轮不训练、不推理|','|评测|IoU≥0.5，一对一最大二分图匹配；conf .001，NMS .7|','|输入|960，全图+1024切片，步长768|','|预算|100/300/1000|','|短边口径|原图框短边×960/原图长边；不是切片内尺寸|','','## 全部预算的候选召回','','|组别|K|匹配/844|宏|微|seen宏|seen微|novel宏|novel微|平均候选|分类正确微召回|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for mode,rows in results.items():
 for k in [100,300,1000]:
  r=rows[f'proposal_R50_K{k}'];lines.append(f'|{mode}|{k}|{r["matched"]}/844|'+ '|'.join(f'{r[x]:.2%}' for x in ['macro','micro','seen_macro','seen_micro','novel_macro','novel_micro'])+f'|{r["mean_candidates"]:.1f}|{rows[f"class_R50_K{k}"]["micro"]:.2%}|')
lines+=['','## 四档短边召回（全部预算）','','|组别|K|<8|8–16|16–32|≥32|','|---|---:|---:|---:|---:|---:|']
for mode,rows in results.items():
 for k in [100,300,1000]:lines.append(f'|{mode}|{k}|'+ '|'.join(f'{s["matched"]}/{s["gt"]} ({s["recall"]:.2%})' for s in rows[f'proposal_R50_K{k}']['size_bins'])+'|')
lines+=['','## 辅助AP50','','|组别|总体|已见|未见|','|---|---:|---:|---:|']
for mode,r in results.items():lines.append('|'+mode+'|'+'|'.join(f'{r[k]:.2%}' for k in ['AP50','seen_AP50','novel_AP50'])+'|')
lines+=['','## 判断与边界','全参数混合相对提示全图改善极小目标召回，但未见类召回下降；当前四组末轮未证明“不牺牲开放词汇的小目标提升”。提示混合未带来整体明确收益。宏平均为13类等权；微平均为实例等权。已见/未见微平均分母单列于summary。','本轮只补齐四档尺寸及seen/novel微平均，既有总量与逐类命中全部回归一致；AP50和图片均为历史产物复用，不是新增推理。','v4与DS报告仅作为背景：AP50优先的旧建议已被召回优先覆盖，DS扩样脚本缺少全图的历史问题使其不能作为严格同几何对照；候选饱和不等于高召回。','不外推到真实未知类、无人机或独立验证集；单种子开发集反复使用。与VLM小目标分类分母不同，不相乘。下一步应由中控推进同图端到端验收，不重复本轮训练。','','## 固定可视化','复用四组原有fixed_samples.jpg（4张全图拼图）与class_crops_1至4.jpg（合计13类局部），选择清单一致，显示阈值0.1；仅本地保存。']
for mode in results:lines.append(f'- [{mode}固定全图](visual_samples/{mode}/fixed_samples.jpg)；该目录包含13类局部和选择清单。')
lines+=['','## 完整配置与来源','```json',json.dumps(dict(config=meta,sources=sources,full_parameters=configs),ensure_ascii=False,indent=2),'```']
(O/'report.md').write_text('\n'.join(lines),encoding='utf-8')
status=dict(branch='detection',thread='01a1ed9c-9a69-7a81-8ba8-1bde974588a6',state='done',summary='完成A：四组v5缓存统一召回分析；全参数混合的小目标改善伴随未见类退化，未证明无损开放词汇提升。',artifacts=['reports/detection_round1/report.md','reports/detection_round1/summary.json','reports/detection_round1/visual_samples','detection_round1.py'],metrics={'new_training':0,'new_inference':0,'images':56,'gt':844,'k1000':{m:r['proposal_R50_K1000'] for m,r in results.items()}},next='中控验收本轮聚合结果，衔接同图端到端分类/去重评测；不重复训练。',blocked_reason=None,updated_at=datetime.now(timezone(timedelta(hours=8))).isoformat())
Path('orchestrator/status/detection.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
