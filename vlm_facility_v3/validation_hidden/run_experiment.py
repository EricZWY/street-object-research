"""Batch-one offline VLM runner with finite JSON decoding and resumable records."""
import argparse, json, os, hashlib, time, platform
from pathlib import Path
from datetime import datetime, timezone
from contract import ROOT, prompt, allowed_completions, disposition
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def selected(rows,group):
 if group!='E0':return rows
 labels={r['id']:r for r in read(ROOT/'labels_v2_provisional.json')}
 ids=['im23_B_0072']
 for code in ['N','U','C01','C03','C10']:
  options=[r['id'] for r in rows if labels[r['id']]['suggested_prediction_id']==code and r['id'] not in ids]
  if options:ids.append(options[0])
 ids+=(r['id'] for r in rows if r['id'] not in ids)
 return [next(r for r in rows if r['id']==i) for i in ids[:6]]
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--group',choices=['E0','E1','E2','E3','E4'],required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--preflight',action='store_true');ap.add_argument('--model',default='D:/StreetObjectVLM/models/Qwen3-VL-4B-Instruct');a=ap.parse_args()
 rows=selected(read(ROOT/'data/manifest.json'),a.group);context='256' if a.group in ['E0','E2','E4'] else '2x';minimum=65536 if a.group in ['E0','E3','E4'] else 4096
 for r in rows:
  for k in ['crop',context]:assert sha(ROOT/r['inputs'][k]['path'])==r['inputs'][k]['sha256']
 print(f'Input verification passed: {a.group}, {len(rows)} candidates',flush=True)
 if a.preflight:return
 os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME='D:/StreetObjectVLM/cache/huggingface')
 import torch, transformers, bitsandbytes, PIL
 from PIL import Image
 from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,BitsAndBytesConfig
 from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
 params=dict(group=a.group,sample_ids=[r['id'] for r in rows],model=a.model,target_min_pixels=minimum,context_min_pixels=4096,max_pixels=262144,context=context,batch_size=1,seed=17,threads=4,memory_fraction=.75,max_new_tokens=32,do_sample=False,quantization='NF4 double quant',compute_dtype='bfloat16',attention='sdpa',prompt=prompt(),versions=dict(python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,bitsandbytes=bitsandbytes.__version__,pillow=PIL.__version__),source_hashes={p.name:sha(p) for p in [ROOT/'run_experiment.py',ROOT/'contract.py',ROOT/'vocabulary.json',ROOT/'labels_v2_provisional.json',ROOT/'data/manifest.json',ROOT/'data/ground_truth.json']},weights={p.name:sha(p) for p in sorted(Path(a.model).glob('*.safetensors'))})
 run=ROOT/'runs'/a.group
 if run.exists():
  if not a.resume:raise RuntimeError('Existing run; use --resume')
  assert read(run/'parameters.json')==params,'Resume parameters or source changed'
 else:
  run.mkdir(parents=True);(run/'predictions').mkdir();write(run/'parameters.json',params)
 pending=[r for r in rows if not (run/'predictions'/f"{r['id']}.json").exists()]
 if not pending:print('Already completed',flush=True);return
 lock=run/'active.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
 start=time.time();session=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
 try:
  write(run/'status.json',dict(status='loading',time=now()))
  free,total=torch.cuda.mem_get_info();assert free>=4*1024**3,'Need at least 4 GiB free; do not kill other applications'
  torch.manual_seed(17);torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.75)
  q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
  model=Qwen3VLForConditionalGeneration.from_pretrained(a.model,local_files_only=True,quantization_config=q,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa').eval()
  proc=AutoProcessor.from_pretrained(a.model,local_files_only=True,min_pixels=4096,max_pixels=262144)
  choices=[proc.tokenizer.encode(s,add_special_tokens=False) for s in allowed_completions()]
  assert all(proc.tokenizer.decode(t,skip_special_tokens=True)==s for t,s in zip(choices,allowed_completions()))
  assert max(map(len,choices))+1<=32
  eos=proc.tokenizer.eos_token_id;assert isinstance(eos,int)
  def resized(im,low):
   h,w=smart_resize(im.height,im.width,factor=32,min_pixels=low,max_pixels=262144)
   return im.resize((w,h),Image.Resampling.BICUBIC)
  for index,r in enumerate(pending):
   images=[resized(Image.open(ROOT/r['inputs'][k]['path']).convert('RGB'),minimum if k=='crop' else 4096) for k in ['crop',context]]
   messages=[{'role':'user','content':[{'type':'image','image':im} for im in images]+[{'type':'text','text':prompt()}]}]
   text=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
   inputs=proc(text=[text],images=images,return_tensors='pt').to('cuda');length=inputs['input_ids'].shape[1]
   grids=inputs['image_grid_thw'].tolist()
   assert all([g[1]*16,g[2]*16]==[im.height,im.width] for g,im in zip(grids,images)),'Processor unexpectedly resized an input'
   def allowed(batch,tokens):
    prefix=tokens.tolist()[length:];valid=set()
    for c in choices:
     if c[:len(prefix)]==prefix:valid.add(c[len(prefix)] if len(prefix)<len(c) else eos)
    if not valid:raise RuntimeError('Invalid constrained generation prefix')
    return sorted(valid)
   torch.cuda.reset_peak_memory_stats();t=time.time()
   with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=32,do_sample=False,prefix_allowed_tokens_fn=allowed,eos_token_id=eos,pad_token_id=eos)
   torch.cuda.synchronize();seconds=time.time()-t;raw=proc.tokenizer.decode(out[0,length:],skip_special_tokens=True)
   record=dict(id=r['id'],raw=raw,**disposition(raw),seconds=seconds,grids=grids,visual_tokens=[g[0]*g[1]*g[2]//4 for g in grids],input_sizes=[im.size for im in images],inputs=[r['inputs'][k] for k in ['crop',context]],peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,time=now())
   write(run/'predictions'/f"{r['id']}.json",record)
   done=len(rows)-len(pending)+index+1;eta=(time.time()-start)/(index+1)*(len(pending)-index-1)
   print(f'{a.group} [{done}/{len(rows)}] {r["id"]} -> {raw} {seconds:.1f}s peak={record["peak_reserved_mib"]:.0f}MiB ETA~{eta/60:.1f}min',flush=True)
   with (run/'progress.log').open('a',encoding='utf8') as log:log.write(f'{now()} {done}/{len(rows)} {r["id"]} {raw} {seconds:.2f}s ETA={eta:.1f}s\n')
   write(run/'status.json',dict(status='running',completed=done,total=len(rows),time=now()))
   if not record['format_valid']:raise RuntimeError('Constraint failure; raw output preserved')
  write(run/'status.json',dict(status='completed',completed=len(rows),time=now()))
 except BaseException as exc:
  write(run/'status.json',dict(status='failed',error=repr(exc),time=now()));raise
 finally:
  write(run/f'session_{session}.json',dict(seconds=time.time()-start,time=now()));lock.unlink(missing_ok=True)
if __name__=='__main__':main()
