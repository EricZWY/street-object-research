import json,time,yaml,torch,clip
from pathlib import Path
from PIL import Image
from torch.nn import functional as F
o=Path(__file__).parent;r=o.parents[1]/'data/SUES-200-512x512';tr=sorted(int(x) for x in yaml.safe_load((o/'indexs.yaml').read_text())['index']);te=sorted(set(range(1,201))-set(tr));assert len(te)==80
torch.manual_seed(17);torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.6);model,prep=clip.load('ViT-B/32',device='cuda');model.eval()
@torch.no_grad()
def emb(paths):
 v=[]
 for i in range(0,len(paths),8):
  x=torch.stack([prep(Image.open(p).convert('RGB')) for p in paths[i:i+8]]).cuda();v.append(F.normalize(model.encode_image(x).float()))
 return torch.cat(v)
g=emb([r/'satellite-view'/f'{s:04}'/'0.png' for s in range(1,201)])
def query(s,h,f):return r/'drone_view_512'/f'{s:04}'/str(h)/f'{f}.jpg'
train=emb([query(s,h,f) for s in tr for h in (150,200,250,300) for f in (0,12,25,37)]).reshape(120,16,-1)
q=emb([query(s,h,0) for s in te for h in (150,200,250,300)]);y=torch.tensor(te,device='cuda').repeat_interleave(4)-1
def ranks(v):return (v>=v.gather(1,y[:,None])).sum(1).tolist()
base=ranks(q@g.T);head=torch.nn.Linear(512,512,bias=False,device='cuda');torch.nn.init.zeros_(head.weight);opt=torch.optim.AdamW(head.parameters(),lr=.0005,weight_decay=.01);gt=g[torch.tensor(tr,device='cuda')-1]
for epoch in range(30):
 for idx in torch.randperm(120,device='cuda').split(40):
  x=train[idx,torch.randint(16,(40,),device='cuda')];z=F.normalize(x+head(x));sim=z@gt[idx].T/.07;t=torch.arange(40,device='cuda');loss=(F.cross_entropy(sim,t)+F.cross_entropy(sim.T,t))/2;opt.zero_grad();loss.backward();opt.step()
 print('epoch',epoch+1,'/30',flush=True)
with torch.no_grad():adapt=ranks(F.normalize(q+head(q))@g.T)
torch.save(head.state_dict(),o/'adapter.pt');(o/'retrieval.json').write_text(json.dumps(dict(test=te,train=tr,base=base,adapt=adapt)));print('COMPLETE',[(sum(x<=k for x in base),sum(x<=k for x in adapt)) for k in [1,5,10]],flush=True)
