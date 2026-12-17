import json,sys,zipfile,torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from transformers import CLIPVisionConfig,CLIPVisionModelWithProjection
from metadata_reader import metadata
o=Path(__file__).parent;b=o.parents[1];r=b/'data/SUES-200-512x512';p=b/'weights/GeoBridge/best_net.pth'
torch.cuda.set_per_process_memory_fraction(.65);torch.set_num_threads(4)
def parameters(obj,prefix=''):
 for k,v in obj._parameters.items():
  if v is not None:yield prefix+k,v
 for k,m in obj._modules.items():
  if m is not None:yield from parameters(m,prefix+k+'.')
ck=metadata(p);z=zipfile.ZipFile(p);base=z.namelist()[0].split('/')[0]+'/data/'
def encoder(name):
 v=ck._modules[name+'_encoder']._modules['CLIP'];cfg=CLIPVisionConfig(hidden_size=1024,intermediate_size=4096,num_attention_heads=16,num_hidden_layers=24,patch_size=14,image_size=224,projection_dim=768)
 with torch.device('meta'):model=CLIPVisionModelWithProjection(cfg)
 state={}
 for part in ['vision_model','visual_projection']:
  for k,(key,off,shape,strides) in parameters(v._modules[part],part+'.'):
   assert off==0;state[k]=torch.frombuffer(bytearray(z.read(base+key)),dtype=torch.float32).reshape(shape)
 # position_ids is a generated constant in transformers versions where persistent
 for k,t in model.state_dict().items():
  if k.endswith('position_ids'):state[k]=torch.arange(t.numel()).reshape(t.shape)
 model.load_state_dict(state,strict=True,assign=True)
 # restore nonpersistent position IDs after meta construction
 model.vision_model.embeddings.position_ids=torch.arange(257).reshape(1,-1)
 return model.cuda().eval()
prep=transforms.Compose([transforms.Resize((224,224),interpolation=transforms.InterpolationMode.BICUBIC),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
@torch.inference_mode()
def vectors(name,paths):
 model=encoder(name);out=[]
 for p in paths:
  emb=model(prep(Image.open(p).convert('RGB'))[None].cuda()).image_embeds;out.append(torch.nn.functional.normalize(emb.float()).cpu())
 return torch.cat(out)
gallery=vectors('satellite',[r/'satellite-view'/f'{s:04}'/'0.png' for s in range(1,201)])
queries=vectors('drone',[r/'drone_view_512'/f'{s:04}'/str(h)/'0.jpg' for s in range(1,201,20) for h in [150,200,250,300]])
scores=queries@gallery.T;ids=[s for s in range(1,201,20) for h in range(4)];ranks=[int((v>=v[s-1]).sum()) for s,v in zip(ids,scores)];(o/'geobridge_ranks.json').write_text(json.dumps(ranks));print('COMPLETE',ranks,flush=True)
