"""Offline, resumable execution; no ground-truth or detector labels enter prompts."""
import argparse,os,time,sys,traceback,platform
from common import *
ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['S12','S3'],required=True);ap.add_argument('--variant',choices=list(VARIANTS),required=True);ap.add_argument('--run-name',required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--resume',action='store_true');ap.add_argument('--preflight',action='store_true');ap.add_argument('--model',default=r'D:\StreetObjectVLM\models\Qwen3-VL-4B-Instruct');args=ap.parse_args()
if Path(args.run_name).name!=args.run_name:ap.error('run-name must be a directory name')
rows=[r for r in read(ROOT/'data/manifest.json') if r['split']==args.stage]
if args.limit:rows=rows[:args.limit]
for row in rows:
 for key in ['crop','context']:
  if sha(ROOT/'data'/row[key])!=row[key+'_sha256']:raise RuntimeError('Image checksum mismatch '+row['id'])
if args.stage=='S3':
 selection=read(ROOT/'selection.json')
 if not selection.get('approved_for_s3') or selection.get('variant')!=args.variant:raise RuntimeError('S3 is gated: inspect S12 results and set selection.json with rationale first')
if args.preflight:
 print(json.dumps({'status':'preflight_passed','samples':len(rows),'variant':args.variant,'prompt':prompt(args.variant)}));sys.exit(0)
run=ROOT/'runs'/args.run_name
if run.exists() and not args.resume:raise RuntimeError('Existing run; use --resume for identical configuration')
run.mkdir(parents=True,exist_ok=True)
lock=run/'active.lock'
try:fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
except FileExistsError:raise RuntimeError('Run lock exists; verify no worker before manually removing stale lock')
os.write(fd,str(os.getpid()).encode());os.close(fd)
def log(s):
 line=time.strftime('%Y-%m-%dT%H:%M:%S')+' '+str(s);print(line,flush=True)
 with (run/'run.log').open('a',encoding='utf-8') as f:f.write(line+'\n')
try:
 os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['HF_HOME']=str(ROOT.parent/'cache/huggingface')
 import torch,transformers,bitsandbytes
 from transformers import Qwen3VLForConditionalGeneration,AutoProcessor,BitsAndBytesConfig
 from PIL import Image
 torch.manual_seed(17);torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.75)
 free,total=torch.cuda.mem_get_info()
 if free<4*1024**3:raise RuntimeError('Less than 4GiB GPU memory free; wait for user workload, do not kill other processes')
 params=dict(stage=args.stage,variant=args.variant,limit=args.limit,model=str(Path(args.model).resolve()),model_sha256={p.name:sha(p) for p in sorted(Path(args.model).glob('*.safetensors'))},config_sha256=sha(Path(args.model)/'config.json'),processor_sha256={p.name:sha(p) for p in Path(args.model).glob('*processor*.json')},code={n:sha(ROOT/n) for n in ['run_pilot.py','common.py']},manifest_sha256=sha(ROOT/'data/manifest.json'),sample_ids=[r['id'] for r in rows],prompt=prompt(args.variant),seed=17,precision='NF4 double quant, BF16 compute',batch=1,attention='sdpa',min_pixels=4096,max_pixels_per_image=262144,max_new_tokens=160,do_sample=False,memory_fraction=.75,torch=torch.__version__,transformers=transformers.__version__,bitsandbytes=bitsandbytes.__version__,python=platform.python_version())
 if (run/'parameters.json').exists() and read(run/'parameters.json')!=params:raise RuntimeError('Resume configuration/hash mismatch')
 write(run/'parameters.json',params);(run/'predictions').mkdir(exist_ok=True)
 done={p.stem for p in (run/'predictions').glob('*.json')};start=time.perf_counter();session_count=0
 write(run/'status.json',dict(status='loading',done=len(done),total=len(rows)));log(f'Loading model; {len(done)} completed samples')
 q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
 model=Qwen3VLForConditionalGeneration.from_pretrained(args.model,local_files_only=True,quantization_config=q,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa').eval()
 proc=AutoProcessor.from_pretrained(args.model,local_files_only=True,min_pixels=4096,max_pixels=262144)
 for row in rows:
  if row['id'] in done:continue
  keys=['crop']+(['context'] if VARIANTS[args.variant][0]=='context' else [])
  images=[Image.open(ROOT/'data'/row[k]).convert('RGB') for k in keys]
  content=[{'type':'image','image':str(ROOT/'data'/row[k])} for k in keys]+[{'type':'text','text':params['prompt']}]
  text=proc.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
  inputs=proc(text=[text],images=images,return_tensors='pt').to('cuda');t=time.perf_counter()
  with torch.inference_mode():out=model.generate(**inputs,max_new_tokens=params['max_new_tokens'],do_sample=False)
  torch.cuda.synchronize();answer=proc.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
  parsed=parse(answer);grid=inputs.get('image_grid_thw')
  write(run/'predictions'/f"{row['id']}.json",dict(id=row['id'],raw=answer,parsed=parsed,valid_json=parsed is not None,retained=parsed is None or parsed['decision']!='background',seconds=time.perf_counter()-t,input_tokens=int(inputs.input_ids.shape[1]),output_tokens=int(out.shape[1]-inputs.input_ids.shape[1]),image_grid_thw=grid.tolist() if grid is not None else None,original_input_sizes=[im.size for im in images]))
  done.add(row['id']);session_count+=1;elapsed=time.perf_counter()-start;eta=elapsed/session_count*(len(rows)-len(done))
  write(run/'status.json',dict(status='running',done=len(done),total=len(rows),eta_seconds=eta));log(f'{len(done)}/{len(rows)} ETA={eta:.0f}s valid={parsed is not None} GPU={torch.cuda.memory_allocated()/2**20:.0f}MiB')
  del inputs,out
 write(run/'runtime.json',dict(gpu=torch.cuda.get_device_name(),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,session_seconds=time.perf_counter()-start))
 write(run/'status.json',dict(status='completed',done=len(done),total=len(rows)));write(run/'exit.json',{'exit_code':0});log('COMPLETED')
except BaseException:
 write(run/'status.json',dict(status='failed',traceback=traceback.format_exc()));write(run/'exit.json',{'exit_code':1});raise
finally:lock.unlink(missing_ok=True)
