import json,shutil,collections
from pathlib import Path
from PIL import Image,ImageDraw
b=Path(r'E:\CodexWorkspace\StreetObject_DataPlan');o=b/'reports/sues_retrieval_v2';s=json.loads((o/'summary.json').read_text());r=json.loads((o/'retrieval.json').read_text());p=json.loads((o/'parameters.json').read_text());e=json.loads((o/'extra_parameters.json').read_text());p.pop('modes',None);p.pop('click_shift',None);p.update(e);(o/'resolved_parameters.json').write_text(json.dumps(p,indent=2),encoding='utf8')
c=Image.new('RGB',(1536,1024));d=ImageDraw.Draw(c)
for row,scene in enumerate([61,121]):
 for col,mode in enumerate(['center','building_crop','blank']):
  im=Image.open(o/f'{mode}_{scene}.jpg');c.paste(im,(col*512,row*512));d.text((col*512+5,row*512+5),f'{scene} {mode}: green reference / red prediction',fill='red')
c.save(o/'building_ablation.jpg')
text='''# SUES场景检索与建筑误差诊断

## 结论
本轮实际执行40张无人机查询×200张卫星图=8000对SVI打分。最大目标置信logit作为检索分数时，Top-1=0/40，Top-5=4/40。这是SVI临时检索适配的表现，不是官方SUES基线或专用检索模型成绩。SVI原训练任务是给定参考图的目标框预测，目标置信度没有跨场景检索校准，不能把这次失败推广到无人机—卫星匹配本身。

## 协议与参数
|项目|设置|
|---|---|
|查询|10场景0001起步长20，150/200/250/300m各帧0，共40张|
|卫星候选|全部200张，包括正确场景，每查询只有场景ID相同者为正|
|成功定义|正确场景排名≤K，所有同分按最坏排名|
|输入|查询拉伸512×256，参考1024×1024，PIL bilinear|
|模型|原SVI权重、冻结推理、FP32、batch1、epochs0、无学习率|
|计算|seed0，4线程，GPU限额60%，CPU缓存200个参考特征|
|原始分数|9-anchor所有位置最大objectness logit|
|校准分数|原始分数减去同卫星空白查询的最大logit|
|全局特征对照|共享骨干原始RGB特征全局均值池化、L2归一化余弦；非专门训练的检索嵌入|
|建筑诊断|4建筑×150m，中心点击/建筑内点击/人工建筑区域裁剪/空白查询，共16次|

固定权重、版本、哈希、归一化、点击与裁剪坐标、anchors见resolved_parameters.json。缓存拆分与完整forward在一个实际样本上逐元素最大差为0；不是全部样本等价验证。完整逐候选分数保留retrieval.json。

## 检索成功率
|方法|Top-1|Top-5|Top-10|
|---|---|---|---|
'''
for name in ['objectness','blank_subtracted','pooled_cosine']:
 v=s[name];text+=f"|{name}|{v['R1']:.1%}|{v['R5']:.1%}|{v['R10']:.1%}|\n"
text+='\n40查询只有10个独立场景，不是官方划分的全量测试；不把高度重复当独立地点。均匀随机排序期望Top-1为0.5%，Top-5为2.5%，此处未实跑随机基线。\n\n## 建筑诊断\n|输入|IoU>0.5成功数|平均IoU|\n|---|---|---|\n'
for name,v in s['building'].items():text+=f"|{name}|{v['success']}/{v['n']}|{v['mean_iou']:.3f}|\n"
text+='''
建筑框沿用上一轮助手事后粗标注，非独立真值。0001结果靠近阈值，成功数敏感。人工点击落在建筑屋面/建筑区域，裁剪由助手目视确定，不是自动检测器性能；0001/0041为建筑组合范围，不能声称严格单栋边界。

## 原因判断与后续
1. 目标置信度不等于图像匹配置信度；原始排序、空白扣分、全局池化三种简易适配均未取得Top-1命中，当前SVI不能直接充当场景检索器。
2. 指向建筑内部没有改善两处错误；只保留建筑附近区域也未提升成功数。因此不能把问题仅归于点击位于广场或查询背景干扰。
3. 空白查询仍能获得2/4粗建筑框成功，与前轮错配查询输出稳定相互印证：卫星端显著目标/位置先验可能贡献较大。不能据此说查询通道在所有输入上完全无效。
4. 前轮补边仅修复0041的一个高度案例，属于有限的输入几何收益，不能解释0061/0121误选广场。
5. 本轮没有训练、独立精确GT或专用检索基线，无法判定更换模型/域适配后的上限。当前结果不足以支持继续沿原SVI分数刷检索指标。

下一步建议先建立SUES专用检索模型基线，单独验证图像级匹配；建筑定位部分保留当前负结果，复核建筑框后再尝试带正确/错配查询监督的适配，促使模型利用跨视角证据。暂不开展小设施实验。
'''
text+=f"\n峰值allocated显存{s['peak_MiB']:.1f} MiB。\n";(o/'report.md').write_text(text,encoding='utf8');shutil.copy2(b/'scripts/sues_retrieval_v2.py',o/'sues_retrieval_v2.py')
with (b/'HANDOFF.md').open('a',encoding='utf8') as f:f.write('\n## SUES检索与建筑消融补充\nreports/sues_retrieval_v2/report.md：40查询×200卫星，SVI最大objectness检索Top1=0/40、Top5=4/40；扣空白先验及全局池化均Top1=0。不是专用检索基准。4建筑150m，建筑内点击/裁剪/空白均2/4粗框成功，未改善广场误选。完整配置resolved_parameters.json，代码与分数已留档。下一步专用图像检索模型基线，继续仅建筑，不做小设施。\n')
print('saved')
