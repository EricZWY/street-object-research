import json,argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from recall_metrics_v5 import recall_metrics
ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);a=ap.parse_args();w=a.workspace;o=w/'reports/vistas_scale_recall_v5';o.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf8'))
rows={};curves={};params={}
for mode in ['prompt','full']:
 for view in ['full','mixed']:
  name=f'vistas_scale_v5_{mode}_{view}';r=w/'runs'/name
  if not (r/'tuned_summary.json').exists():continue
  rows[name]=read(r/'tuned_summary.json');params[name]=read(r/'resolved_parameters.json');curves[name]=[]
  for ep in [0,5,10,15,20,25,30]:
   p=r/(('baseline' if ep==0 else 'tuned' if ep==30 else f'epoch_{ep}')+'_summary.json')
   if p.exists():curves[name].append({'epoch':ep,'recall':read(p)['recall'],'AP50':read(p)['AP50']})
summary={'results':rows,'curves':curves,'complete':len(rows)==4}
(o/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
lines=['# 整图与混合尺度训练：以召回率为主','',f'已完成 {len(rows)}/4 组；只有complete=true时本轮全部结束。','',
'主指标：IoU≥0.5下最大二分图一对一匹配的类别无关候选召回率，候选按原始分数排序，阈值0.001，K=100/300/1000。不同类别重复框仍占预算；一框最多匹配一个GT。宏平均防止路灯实例主导；另报已见、未见宏召回和分类正确召回。AP仅辅助。','',
'|组别|K100宏召回|K300宏召回|K1000宏召回|K1000微召回|已见宏召回|未见宏召回|AP50辅助|','|---|---:|---:|---:|---:|---:|---:|---:|']
for n,s in rows.items():
 rr=s['recall'];t=rr['proposal_R50_K1000_s0.001'];v=[rr[f'proposal_R50_K{k}_s0.001']['macro_recall'] for k in [100,300,1000]]+[t['micro_recall'],t['seen_macro'],t['novel_macro'],s['AP50']];lines.append('|'+n+'|'+'|'.join(f'{x*100:.2f}' for x in v)+'|')
lines+=['','## 关键参数','', '|参数|设置|','|---|---|','|训练图/开发图|548/56，8已见/5未见|','|Epoch / Batch|30 / 1|','|提示学习率|0.0002|','|全参数参照网络学习率|0.00001|','|学习率衰减|线性降至初值10%|','|输入/切片/步长|960/1024/768|','|混合训练|50%整图＋50%均匀网格切片；相同更新次数|','|网络状态|prompt冻结；full训练所有可学习网络参数，DFL积分权重与BN运行统计固定|','|评测|真实全图＋切片，conf .001，NMS .7，每图1000候选|','|评测间隔|每5轮；固定末轮报告，不按AP选权重|','',
'全参数参照用于已见类可训练性诊断，不能宣称保留开放词汇能力。混合训练包含空切片与所有正面积截断框；两种视图保持相同步数，但目标曝光数量不同。已有DS扩样评测代码实际缺少整图，旧报告不能作为本轮严格对照。固定56张开发集已被反复使用，正式validation未用。',
'','每组run目录保留参数、每5轮checkpoint、召回预算曲线数据、固定4张整图和13个局部样本。VLM尚未接入，候选召回不是最终识别率。','']
if rows:
 fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
 for n,cc in curves.items():
  for aa,key in zip(ax,['seen_macro','novel_macro']):aa.plot([v['epoch'] for v in cc],[v['recall']['proposal_R50_K300_s0.001'][key]*100 for v in cc],marker='o',label=n.replace('vistas_scale_v5_',''))
 for aa,title in zip(ax,['Seen proposal recall @300','Novel proposal recall @300']):aa.set(xlabel='Epoch',ylabel='Recall (%)',ylim=(0,100),title=title);aa.legend(fontsize=8)
 fig.savefig(o/'recall_curves.png',dpi=150);plt.close(fig);lines+=['![召回曲线](recall_curves.png)','']
for n,p in params.items():
 p['manifest'].pop('train',None);p['manifest'].pop('dev',None);lines+=['## '+n,'```json',json.dumps(p,indent=2),'```']
(o/'report.md').write_text('\n'.join(lines),encoding='utf8');print('Summary complete='+str(summary['complete']),flush=True)
