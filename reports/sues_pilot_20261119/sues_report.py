import json
from pathlib import Path
from PIL import Image,ImageDraw
b=Path(r'E:\CodexWorkspace\StreetObject_DataPlan');o=b/'reports/sues_pilot_20261119'
a=json.loads((o/'audit.json').read_text());det=json.loads((o/'detection.json').read_text());lines=['# SUES-200小样本检查（2026-11-19）','','## 完整性','全量解压、ZIP CRC与图像解码通过。'+str(a['images'])+'张图像；尺寸统计：'+str(a['dimensions'])+'。包内没有独立坐标、姿态、标注文件。EXIF抽样见sample_metadata.json；未对全库EXIF作无GPS断言。','','## 方案与参数','未训练；固定场景0001、0021、0041、0061、0081、0101、0121、0141、0161、0181，固定帧0。并非官方测试集评测。','','|实验|输入/样本|参数|','|---|---|---|','|SIFT、ORB检索|40无人机查询（10场景×4高度），200卫星候选|1500特征，ratio=.75，RANSAC=5px，CPU四线程，seed17|','|YOLO-World L零样本|10张150m影像，各512/1024输入|FP32，batch1，conf=.1，IoU=.7，max_det100，epoch0，显存限额50%|','','完整参数见parameters.json和detection.json；不使用SUES专用训练权重。','检索按单应性RANSAC内点数排序；同分报告最好/最坏排名，Recall按最坏排名计算，避免全零分时虚假命中。','','## 检索结果','|方法|高度|R@1|R@5|正确配对内点中位数|','|---|---|---|---|---|']
for method in ['SIFT','ORB']:
 for h,v in json.loads((o/(method+'_summary.json')).read_text()).items():lines.append(f"|{method}|{h}|{v['recall1_conservative']:.0%}|{v['recall5_conservative']:.0%}|{v['median_true_inliers']}|")
lines+=['','## 设施检测抽样','|输入|预测框数|有输出图片数|','|---|---|---|']
for size in [512,1024]:
 r=[r for r in det['rows'] if r['size']==size];lines.append(f"|{size}|{sum(len(x['boxes']) for x in r)}|{sum(bool(x['boxes']) for x in r)}/10|")
lines+=['峰值PyTorch allocated显存：%.1f MiB。'%det['peak_allocated_MiB'],'预测框数不是准确率，没有检测GT，不能计算AP50；1024只是对512原图上采样，不会恢复丢失的细节。','','## 研究贡献与下一步','本次为数据与方法适用性诊断。局部特征结果只说明这两种未学习基线的表现，不能推断专用跨视角模型上限。场景检索正确也不等于设施实例定位正确。','数据可用于补充真实空中视角；设施识别主评测仍应使用有类别标注的Vistas。要用于研究B的米制定位，仍需场景地理位置、影像配准/相机几何、设施独立坐标真值。','优先逐图复核道路设施可见性，并寻找场景ID对应位置及高分辨率原图，再决定是否自采；暂不依据这些样本开展大规模训练。','','## 可复现文件','sues_pilot.py与sues_detection.py为实际脚本；audit.json、逐查询结果、逐框结果、overview.jpg和detect_*.jpg均保留。']
(o/'report.md').write_text('\n'.join(lines),encoding='utf8')
c=Image.new('RGB',(1024,5*536),'white');d=ImageDraw.Draw(c)
for row,s in enumerate([1,21,41,141,181]):
 for col,size in enumerate([512,1024]):
  c.paste(Image.open(o/f'detect_{s:04}_{size}.jpg'),(col*512,row*536));d.text((col*512,row*536+512),f'scene {s:04} input {size}',fill='black')
c.save(o/'detection_comparison.jpg')
print('\n'.join(lines))
