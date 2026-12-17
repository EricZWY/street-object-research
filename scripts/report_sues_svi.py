import json,shutil
from pathlib import Path
import numpy as np
from PIL import Image
b=Path(r'E:\CodexWorkspace\StreetObject_DataPlan');o=b/'reports/sues_svi_20261130'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
s=read(o/'summary.json');old=[json.loads(x) for x in (b/'runs/cvos_svi_val/predictions.jsonl').read_text().splitlines()][:4];new=[json.loads(x) for x in (o/'source_control/predictions.jsonl').read_text().splitlines()];delta=max(np.max(np.abs(np.array(a['prediction'])-c['prediction'])) for a,c in zip(old,new));assert [x['id'] for x in old]==[x['id'] for x in new]
s['source_control_max_box_delta_px']=float(delta);(o/'summary.json').write_text(json.dumps(s,indent=2),encoding='utf8')
canvas=Image.new('RGB',(1024,1100));canvas.paste(Image.open(o/'stretch_0041_150.jpg'),(0,0));canvas.paste(Image.open(o/'wrong_query_0041_150.jpg'),(0,550));canvas.save(o/'query_swap_comparison.jpg')
text=f'''# CVOGL/SVI → SUES迁移核查（2026-11-30）

## 结论
接口和权重可运行，但当前证据不支持实例条件定位已经迁移成功。错配查询后预测框几乎不变，提示偏移影响更弱。部分框视觉上覆盖主建筑，可能主要依赖卫星图的显著目标或位置先验；这是推断，不能据此说查询分支完全无效。

## 关键参数
|项目|设置|
|---|---|
|模型|CVOS TROGeo，原CVOGL SVI公开权重，736项strict加载|
|训练|epoch 0；不微调；无优化器、学习率|
|样本|固定10场景0001起步长20，4高度，帧0|
|查询/卫星输入|512×256 / 1024×1024；PIL bilinear|
|适配|拉伸40对、等比例补边40对|
|负对照|循环换成下一场景查询40对；150m提示由(256,128)移至(64,64)共10对|
|计算|batch1、FP32、seed0、4线程、GPU显存限额60%|
|归一化|ImageNet mean .485/.456/.406，std .229/.224/.225|
|点击图|沿用原SVI径向距离平方公式；未把中心提示当实例真值|
|解码|官方9-anchor解码；dummy GT仅满足函数接口，不用于任何成绩|

完整参数、权重SHA256及版本见parameters.json；实际脚本sues_svi_transfer.py。卫星512放大至1024不增加真实细节。补边颜色(124,116,104)，查询内容为256平方置于中央。框坐标除2回到原卫星512坐标。

## 结果
130次推理全部完成，无非有限输出。耗时{s['elapsed_seconds']:.1f}秒（不含模型加载），峰值allocated {s['peak_allocated_MiB']:.1f} MiB，reserved {s['peak_reserved_MiB']:.1f} MiB。

|对照相对于拉伸基线|数量|预测框间IoU中位数|平均框中心位移（原卫星像素）|
|---|---|---|---|
'''
for k in ['letterbox','wrong_query','shift_prompt']:
 v=s[k];text+=f"|{k}|{v['n']}|{v['median_prediction_iou']:.6f}|{v['mean_center_shift_px']:.4f}|\n"
text+=f'''
注意：上表IoU衡量输出变化，不是预测与真值的IoU，不是定位准确率。10个场景是开发诊断样本，不能当官方基准或总体统计结论。错配查询并非经人工验证的逐设施负样本；目前只能说明跨场景查询变化对这些输出影响小。

## 原域回归检查
原CVOGL val前4例重新运行，与历史同ID预测框最大坐标差={delta:.8f}px。原域4例平均IoU=0.5879，3/4超过0.5；仅用于排查环境/权重回归，不能作为新基准成绩。

## 可视化观察
已目视对比0041场景150m正确查询与0061错配查询：两者都框住卫星主建筑区域。query_swap_comparison.jpg保留并排流程图。红框为预测，没有绿色真值。每次推理均保存查询、点击位置与预测框图。

## 对研究的贡献与下一步
本轮将问题从传统特征匹配困难推进到已训练定位模型的条件依赖核查。模型可运行、框看似合理，不等于它使用了指定查询或指定设施。
SVI不是检索器，不能与前轮SIFT/ORB的Recall直接比较。SUES没有实例框/对应点标注，不能报告AP50、设施定位成功率或米制误差。
优先为同一卫星场景建立至少两个明确目标的查询点击与卫星代表点/框标注，先进行目标切换测试，再考虑训练。高空大建筑与街道小设施存在任务尺度差异；SUES适合验证跨视角大地物关系，不能替代最终小设施定位集。
若仅验证无人机—卫星场景检索，应使用专用检索模型与官方划分，作为独立辅助实验。
'''
(o/'report.md').write_text(text,encoding='utf8');shutil.copy2(b/'scripts/sues_svi_transfer.py',o/'sues_svi_transfer.py')
with (b/'HANDOFF.md').open('a',encoding='utf8') as f:f.write('\n## 2026-11-30 SUES SVI迁移完成\n报告reports/sues_svi_20261130/report.md。130次推理，40拉伸/40补边/40错配查询/10提示偏移。错配与正确查询框IoU中位0.9652，提示偏移0.9964，不能当定位准确率。原CVOGL前4例回归预测最大差'+str(delta)+'px。无训练，allocated593MiB。下一步实例对应标注与同场景双目标切换验证，避免把卫星主建筑框当跨视角成功。\n')
print('source max delta',delta)
