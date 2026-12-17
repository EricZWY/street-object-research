import sys,json,time,hashlib,subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch,torchvision
from torchvision.transforms import Compose,ToTensor,Normalize
from PIL import Image,ImageDraw
b=Path(r'E:\CodexWorkspace\StreetObject_DataPlan');o=b/'reports/sues_retrieval_v2';o.mkdir(exist_ok=False);log=(o/'run.log').open('w',encoding='utf8')
def say(s):print(s,flush=True);log.write(s+'\n');log.flush()
def save(n,v):(o/n).write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf8')
sys.path.insert(0,str(b/'external/CVOS-Code'));from model.TROGeo import TROGeo
from utils.utils import eval_iou_acc
rev=subprocess.check_output(['git','-C',str(b/'external/CVOS-Code'),'rev-parse','HEAD'],text=True).strip();assert rev=='289602a033d5353d06987a2d56a808e9c938cdad'
torch.manual_seed(0);torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.6)
w=b/'weights/CVOS/model_svi_model_best.pth.tar';c=torch.load(w,map_location='cpu',weights_only=True);state={k.removeprefix('module.'):v for k,v in c['state_dict'].items()}
original=torchvision.models.swin_s
with patch('torchvision.models.swin_s',side_effect=lambda **kw:original(weights=None)):m=TROGeo()
m.load_state_dict(state,strict=True);keys=len(state);del state,c;m=m.cuda().eval()
tr=Compose([ToTensor(),Normalize([.485,.456,.406],[.229,.224,.225])]);anchors=torch.tensor([[37,41],[78,84],[96,215],[129,129],[194,82],[198,179],[246,280],[395,342],[550,573]][::-1],dtype=torch.float32,device='cuda');yy,xx=np.mgrid[:256,:512]
scenes=list(range(1,201,20));root=b/'data/SUES-200-512x512';rows=[];start=time.time()
params=dict(revision=rev,weight_sha256=hashlib.sha256(w.read_bytes()).hexdigest(),state_keys=keys,torch=torch.__version__,torchvision=torchvision.__version__,batch=1,epochs=0,precision='FP32',seed=0,threads=4,memory_fraction=.6,query_size=[512,256],reference_size=[1024,1024],interpolation='PIL bilinear',letterbox_fill=[124,116,104],scenes=scenes,heights=[150,200,250,300],frame=0,modes=['stretch','letterbox','wrong_query','shift_prompt'],click_center=[256,128],click_shift=[64,64],anchors=anchors.cpu().tolist(),decode='official eval_iou_acc; dummy GT ignored; no accuracy computed')
save('parameters.json',params)

import torch.nn.functional as F
@torch.inference_mode()
def context(q,xy=(256,128)):
 x,y=xy;p=((1-np.sqrt((yy-y)**2+(xx-x)**2)/np.hypot(256,512))**2).astype('float32')
 f=m.query_model(m.combine_clickptns_conv(torch.cat((tr(q)[None].cuda(),torch.from_numpy(p)[None,None].cuda()),1)))
 return f.flatten(2).transpose(1,2)
@torch.inference_mode()
def output(ctx,rf):return m.fcn_out(m.cross_attention(x=rf.cuda(),context=ctx)).reshape(1,9,5,64,64)
refs=[];vec=[]
with torch.inference_mode():
 for s in range(1,201):
  r=Image.open(root/'satellite-view'/f'{s:04}'/'0.png').convert('RGB').resize((1024,1024),Image.Resampling.BILINEAR);f=m.reference_model(tr(r)[None].cuda());refs.append(f.cpu());vec.append(F.normalize(f.mean((2,3)),dim=1).cpu())
  if s%20==0:say(f'cache {s}/200')
blank=context(Image.new('RGB',(512,256),(124,116,104)));prior=[float(output(blank,r)[:,:,4].max()) for r in refs];scores=[]
for s in scenes:
 for h in [150,200,250,300]:
  q=Image.open(root/'drone_view_512'/f'{s:04}'/str(h)/'0.jpg').convert('RGB').resize((512,256),Image.Resampling.BILINEAR);ctx=context(q)
  with torch.inference_mode():qv=F.normalize(m.query_model(tr(q)[None].cuda()).mean((2,3)),dim=1).cpu()
  raw=np.array([float(output(ctx,r)[:,:,4].max()) for r in refs]);cos=(torch.cat(vec)@qv.T).flatten().numpy();variants={'objectness':raw,'blank_subtracted':raw-prior,'pooled_cosine':cos}
  for method,v in variants.items():scores.append(dict(scene=s,height=h,method=method,rank=int(sum(v>=v[s-1])),top1=int(v.argmax()+1),scores=v.tolist()))
  say(f'retrieval {s} {h}; elapsed {time.time()-start:.0f}s')
  save('retrieval.json',scores)
# exact-forward check cached computation
with torch.inference_mode():
 ref=Image.open(root/'satellite-view'/f'{s:04}'/'0.png').convert('RGB').resize((1024,1024),Image.Resampling.BILINEAR);pr=((1-np.sqrt((yy-128)**2+(xx-256)**2)/np.hypot(256,512))**2).astype('float32');direct=m(tr(q)[None].cuda(),tr(ref)[None].cuda(),torch.from_numpy(pr)[None].cuda())[0].reshape(1,9,5,64,64);cache_error=float((direct-output(ctx,refs[s-1])).abs().max())
gt=json.loads((b/'reports/sues_svi_20261130/building_annotations.json').read_text())['boxes'];clicks={1:(350,215),41:(260,275),61:(150,300),121:(180,240)};crops={1:(45,140,505,510),41:(0,0,455,400),61:(55,215,365,510),121:(125,130,275,425)};build=[]
def iou(a,c):
 a=np.array(a);c=np.array(c);i=np.maximum(0,np.minimum(a[2:],c[2:])-np.maximum(a[:2],c[:2])).prod();return float(i/(np.prod(a[2:]-a[:2])+np.prod(c[2:]-c[:2])-i))
for s in clicks:
 for mode in ['center','building_click','building_crop','blank']:
  q=Image.open(root/'drone_view_512'/f'{s:04}'/'150/0.jpg').convert('RGB');xy=(256,128)
  if mode=='building_crop':q=q.crop(crops[s])
  if mode=='blank':q=Image.new('RGB',(512,512),(124,116,104))
  if mode=='building_click':xy=(clicks[s][0],clicks[s][1]/2)
  q=q.resize((512,256),Image.Resampling.BILINEAR);out=output(context(q,xy),refs[s-1]);dummy=torch.zeros(1,device='cuda',dtype=torch.long);pred=eval_iou_acc(out,torch.tensor([[0.,0.,1.,1.]],device='cuda'),anchors,dummy,dummy,1024,[.5])[4][0].detach().cpu().numpy()/2
  build.append(dict(scene=s,mode=mode,box=pred.tolist(),iou=iou(pred,gt[str(s)])));im=Image.open(root/'satellite-view'/f'{s:04}'/'0.png').convert('RGB');d=ImageDraw.Draw(im);d.rectangle(gt[str(s)],outline='lime',width=3);d.rectangle(pred.tolist(),outline='red',width=3);im.save(o/f'{mode}_{s}.jpg')
save('building.json',build);summary={method:{'n':40,'R1':sum(r['rank']<=1 for r in scores if r['method']==method)/40,'R5':sum(r['rank']<=5 for r in scores if r['method']==method)/40,'R10':sum(r['rank']<=10 for r in scores if r['method']==method)/40} for method in variants};summary['cache_max_error']=cache_error;summary['building']={mode:{'success':sum(r['iou']>.5 for r in build if r['mode']==mode),'n':4,'mean_iou':float(np.mean([r['iou'] for r in build if r['mode']==mode]))} for mode in ['center','building_click','building_crop','blank']};summary['peak_MiB']=torch.cuda.max_memory_allocated()/2**20;save('summary.json',summary);save('extra_parameters.json',dict(clicks=clicks,crops=crops,score='max raw objectness logit; subtract per-reference blank query prior; cosine pooled shared backbone features',gallery=200,queries=40,cache='CPU FP32 reference features',training_epochs=0));say('COMPLETE '+json.dumps(summary))
