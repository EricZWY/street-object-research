import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
b=Path(r'E:\CodexWorkspace\StreetObject_DataPlan');o=b/'reports/sues_svi_20261130';rows=json.loads((o/'predictions.json').read_text());gt={1:[164,186,391,474],41:[70,78,310,388],61:[105,171,276,310],121:[73,192,322,276]}
def iou(a,c):
 a=np.array(a);c=np.array(c);i=np.maximum(0,np.minimum(a[2:],c[2:])-np.maximum(a[:2],c[:2])).prod();return float(i/(np.prod(a[2:]-a[:2])+np.prod(c[2:]-c[:2])-i))
ann=dict(status='assistant visual coarse annotations; not independently reviewed; post hoc pilot',coordinate_system='original 512 satellite xyxy',definition='axis-aligned extent of visible main building, excluding shadow and surrounding plaza',boxes=gt,excluded={'21':'cross-date appearance and target extent ambiguous','101':'multiple similar buildings, no single intended instance','81,141,161,181':'not selected as single-building cases'})
(o/'building_annotations.json').write_text(json.dumps(ann,indent=2),encoding='utf8');results=[]
for r in rows:
 if r['scene'] not in gt:continue
 r=dict(r);r['reference_box']=gt[r['scene']];r['iou_gt']=iou(r['box_512'],r['reference_box']);results.append(r)
summary={}
for mode in ['stretch','letterbox','wrong_query','shift_prompt']:
 rr=[r for r in results if r['mode']==mode];summary[mode]=dict(n=len(rr),success=sum(r['iou_gt']>.5 for r in rr),mean_iou=float(np.mean([r['iou_gt'] for r in rr])),per_scene={str(s):[round(r['iou_gt'],3) for r in rr if r['scene']==s] for s in gt})
(o/'building_scores.json').write_text(json.dumps(dict(summary=summary,results=results),indent=2),encoding='utf8');canvas=Image.new('RGB',(1024,1064),'white')
for i,s in enumerate(gt):
 im=Image.open(b/'data/SUES-200-512x512/satellite-view'/f'{s:04}'/'0.png').convert('RGB');d=ImageDraw.Draw(im);d.rectangle(gt[s],outline='lime',width=3)
 r=next(r for r in results if r['mode']=='stretch' and r['scene']==s and r['height']==150);d.rectangle(r['box_512'],outline='red',width=3);d.text((8,8),f'{s:04} IoU={r["iou_gt"]:.3f} GREEN=coarse GT RED=pred',fill='red');canvas.paste(im,((i%2)*512,(i//2)*532))
canvas.save(o/'building_scored_examples.jpg');print(json.dumps(summary,indent=2))
text='''# 建筑匹配成功率补充

本轮只验证较大建筑，不涉及小设施。复用已有推理，无新增训练。
指标：给定正确卫星场景，预测框与建筑粗参考框IoU严格大于0.5算成功。这是条件建筑定位成功率，不是从200图中检索的Recall@1。
参考框由助手目视卫星图与此前查询总览制作，采用可见建筑轴对齐外包框，不含阴影/广场。标注为事后粗标注，已经看过部分预测，不是盲标或独立测试真值；需人工复核，成绩只能作探索性估计。
选4个单体主建筑场景，每场景4高度、同一帧0，共16对。不能把16对当16个独立地点；其余场景排除理由见building_annotations.json。

|方式|成功数|成功率|平均IoU|
|---|---|---|---|
'''
for mode,v in summary.items():text+=f'|{mode}|{v["success"]}/{v["n"]}|{v["success"]/v["n"]:.1%}|{v["mean_iou"]:.3f}|\n'
text+='\n逐场景IoU、原始框和参考框见building_scores.json。可视化绿色为粗参考框，红色为预测。错配仍以原卫星建筑框打分，衡量模型即使查询错误也框住该建筑的程度，不能解释为负样本识别准确率。\n'
(o/'building_report.md').write_text(text,encoding='utf8')
