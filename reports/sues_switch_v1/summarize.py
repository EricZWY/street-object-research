import json
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
o=Path(__file__).parent;r=o.parents[1]/'data/SUES-200-512x512';read=lambda n:json.loads((o/n).read_text());labels=read('labels.json');canvas=Image.new('RGB',(3*256,8*280),'white');d=ImageDraw.Draw(canvas);summary={};lines=[]
for j,name in enumerate(['cvos','gageo']):
 rows=read(name+'_results.json');pair=0;pref=0;hits=0
 for i,(sid,targets) in enumerate(labels.items()):
  good=[];choice=[];vals=[]
  for t,(point,gt) in enumerate(targets):
   row=next(x for x in rows if x['scene']==int(sid) and x['target']==t);a=np.array(row['box']);c=np.array(targets[1-t][1]);inter=np.maximum(0,np.minimum(a[2:],c[2:])-np.maximum(a[:2],c[:2])).prod();other=inter/(np.prod(a[2:]-a[:2])+np.prod(c[2:]-c[:2])-inter);val=row['iou'];hits+=val>.5;good.append(val>.5 and val>other);choice.append(val>other);vals.append(round(val,3));y=(2*i+t)*280
   q=Image.open(r/'drone_view_512'/f'{int(sid):04}'/'150/0.jpg').resize((256,256));x,u=point;ImageDraw.Draw(q).ellipse((x-4,u-4,x+4,u+4),fill='red');canvas.paste(q,(0,y));d.text((0,y+256),f'{sid} target {t+1}',fill='black')
   im=Image.open(r/'satellite-view'/f'{int(sid):04}'/'0.png').convert('RGB').resize((256,256));dd=ImageDraw.Draw(im);dd.rectangle(gt,outline='lime',width=2);dd.rectangle(a.tolist(),outline='red',width=2);canvas.paste(im,((j+1)*256,y));d.text(((j+1)*256,y+256),f'{name} IoU {val:.2f}',fill='black')
  pair+=all(good);pref+=all(choice);lines.append(f'|{sid}|{name}|{vals[0]}|{vals[1]}|')
 summary[name]=dict(single=int(hits),strict_switch=int(pair),both_prefer=int(pref))
canvas.save(o/'switch.jpg');(o/'switch_summary.json').write_text(json.dumps(summary));print(summary,lines)
ret=read('retrieval.json');stats=[]
for s in [2,12,42,52,72,92,122,142]:
 if s in ret['test']:
  i=ret['test'].index(s)*4;stats.append((s,ret['base'][i],ret['adapt'][i]))
print(stats)
text='''# SUES 专项检索与双建筑切换验证

冻结 CLIP ViT-B/32，以 SUES 正配对训练无人机端残差线性映射。使用官方 indexs.yaml 中的 120 个训练地点，剩余 80 个地点测试，图库含全部 200 张卫星图。本轮实现的是自训练专项基线，官方 ViT 权重未参与。训练无人机帧 0/12/25/37，各地点4高度，共1920张。测试固定帧0、4高度，每个地点贡献4条相关查询。

|主要设置|取值|
|---|---|
|轮次 / batch / 学习率|30 / 40地点 / 0.0005|
|可训练参数|262144，零初始化无偏置512维残差映射，仅无人机侧|
|优化器与目标|AdamW，weight decay 0.01，双向批内交叉熵，温度0.07，固定学习率|
|特征|官方CLIP预处理，特征提取batch8，默认CUDA精度，归一化后FP32训练；seed17，每轮3步|
|定位|0轮、batch1；CVOS无人机权重FP32，256/1024输入；GAGeo FP16 autocast，518/518输入，点提示；均用官方权重|

|检索方法|R@1|R@5|R@10|
|---|---:|---:|---:|
|冻结 CLIP|89/320|165/320|206/320|
|SUES 专项训练|91/320|204/320|258/320|

本轮候选覆盖改善，Top-1 增益仅两次命中。固定最终轮次，未据测试成绩选择轮次。未运行全部视频帧、多随机种子或地域外泛化。上轮新增8地点中的官方测试地点，在150m上的名次如下（地点、原始、专项），其余属于训练划分，排除于此对照。
'''+str(stats)+'''

## 双建筑
从既有地点选出同时可见两个可区分建筑目标的4处。固定150米帧0，人工在无人机图点击A/B，并预先保存卫星粗框。两次输入只有点击不同。严格切换要求两个目标都 IoU>0.5 且各自更接近目标框而非另一栋框。弱指标只要求两次均对自身框有更大重叠。选择与标注为单人目视，其中主目标已有上轮经验；比较包含建筑组合，不等同于独立盲测。

|地点|模型|A IoU|B IoU|
|---|---|---:|---:|
'''+ '\n'.join(lines)+'\n\n'+str(summary)+'\n图 switch.jpg 的绿框为对应参考框、红框为预测。检索与定位使用不同测试范围，未将两组指标相乘。完整脚本、标注、模型参数和逐条结果保存在同目录。'
(o/'report.md').write_text(text,encoding='utf8')
