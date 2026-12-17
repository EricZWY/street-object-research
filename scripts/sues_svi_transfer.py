import sys,json,time,hashlib,subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch,torchvision
from torchvision.transforms import Compose,ToTensor,Normalize
from PIL import Image,ImageDraw
b=Path(r'E:\CodexWorkspace\StreetObject_DataPlan');o=b/'reports/sues_svi_20261130';o.mkdir(exist_ok=False);log=(o/'run.log').open('w',encoding='utf8')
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
for mode in params['modes']:
 for s in scenes:
  for h in ([150] if mode=='shift_prompt' else params['heights']):
   qs=scenes[(scenes.index(s)+1)%10] if mode=='wrong_query' else s
   q=Image.open(root/'drone_view_512'/f'{qs:04}'/str(h)/'0.jpg').convert('RGB');r=Image.open(root/'satellite-view'/f'{s:04}'/'0.png').convert('RGB').resize((1024,1024),Image.Resampling.BILINEAR)
   if mode=='letterbox':
    new=Image.new('RGB',(512,256),(124,116,104));new.paste(q.resize((256,256),Image.Resampling.BILINEAR),(128,0));q=new
   else:q=q.resize((512,256),Image.Resampling.BILINEAR)
   x,y=(64,64) if mode=='shift_prompt' else (256,128);prompt=((1-np.sqrt((yy-y)**2+(xx-x)**2)/np.hypot(256,512))**2).astype('float32')
   t=time.perf_counter()
   with torch.inference_mode():
    boxes,_=m(tr(q)[None].cuda(),tr(r)[None].cuda(),torch.from_numpy(prompt)[None].cuda());boxes=boxes.reshape(1,9,5,*boxes.shape[-2:]);assert torch.isfinite(boxes).all();dummy=torch.zeros(1,device='cuda',dtype=torch.long)
    pred=eval_iou_acc(boxes,torch.tensor([[0.,0.,1.,1.]],device='cuda'),anchors,dummy,dummy,1024,[.5])[4][0].cpu().numpy()/2
   torch.cuda.synchronize();row=dict(mode=mode,scene=s,query_scene=qs,height=h,box_512=pred.tolist(),max_objectness_logit=float(boxes[:,:,4].max()),seconds=time.perf_counter()-t);rows.append(row)
   canvas=Image.new('RGB',(1024,550),'white');canvas.paste(q,(0,128));canvas.paste(r.resize((512,512)),(512,0));d=ImageDraw.Draw(canvas);d.ellipse((x-4,y+124,x+4,y+132),fill='red');d.rectangle([pred[0]+512,pred[1],pred[2]+512,pred[3]],outline='red',width=3);d.text((4,520),f'{mode} target satellite {s:04} query {qs:04} height {h}; RED=prediction, no GT',fill='black');canvas.save(o/f'{mode}_{s:04}_{h}.jpg')
   save('predictions.json',rows);elapsed=time.time()-start;say(f'{len(rows)}/130 {mode} {s:04} {h} elapsed={elapsed:.1f}s ETA={elapsed/len(rows)*(130-len(rows)):.1f}s')
def iou(a,b):
 a=np.array(a);b=np.array(b);inter=np.maximum(np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]),0).prod();return float(inter/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter+1e-9))
summary={}
for mode in ['letterbox','wrong_query','shift_prompt']:
 pairs=[(r,next(x for x in rows if x['mode']=='stretch' and x['scene']==r['scene'] and x['height']==r['height'])) for r in rows if r['mode']==mode]
 summary[mode]=dict(n=len(pairs),median_prediction_iou=float(np.median([iou(a['box_512'],c['box_512']) for a,c in pairs])),mean_center_shift_px=float(np.mean([np.linalg.norm((np.array(a['box_512'])[:2]+a['box_512'][2:]-np.array(c['box_512'])[:2]-c['box_512'][2:])/2) for a,c in pairs])))
summary.update(peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,elapsed_seconds=time.time()-start,n=len(rows));save('summary.json',summary);say('COMPLETE '+json.dumps(summary))
