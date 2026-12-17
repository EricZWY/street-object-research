"""Shared offline runtime. Each experiment owns one fresh output directory."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEAD = ("instance_recall_correct_category", "top1_accuracy", "unknown_recall_at_fixed_false_known", "false_known_rate", "small_object_recall")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    temp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rate(n, d):
    return n / d if d else None


def paths():
    return {k: Path(v).expanduser().resolve() for k, v in read(ROOT/"configs/paths.json").items() if "<" not in v}


def run(name, function):
    argparse.ArgumentParser(description=function.__doc__).parse_args()
    p = paths()
    out = p["output"]/name
    out.mkdir(parents=True, exist_ok=False)
    t = time.monotonic()
    result = dict(experiment=name, status="failed", n_images=0, n_instances=0,
                  headline=dict.fromkeys(HEAD), internal_metrics={}, stage_losses={},
                  runtime_seconds=None, peak_vram_mb=None, artifacts=[], failures=[])
    try:
        cfg = read(ROOT/"configs"/(name+".json"))
        save(out/"parameters.json", cfg)
        function(p, cfg, out, result)
        result["status"] = "done"
    except BaseException as exc:
        result["failures"].append(repr(exc))
        if (out/"requests.jsonl").exists():
            result["status"] = "partial"
        raise
    finally:
        result["runtime_seconds"] = time.monotonic()-t
        result["artifacts"] = sorted(f.name for f in out.iterdir() if f.is_file())
        save(out/"result.json", result)


def views(image, box, mode):
    from PIL import ImageDraw
    x,y,w,h = box
    def bounds(f):
        return (max(0, math.floor(x-(f-1)*w/2)), max(0, math.floor(y-(f-1)*h/2)),
                min(image.width, math.ceil(x+(f+1)*w/2)), min(image.height, math.ceil(y+(f+1)*h/2)))
    target = image.crop(bounds(1))
    window = bounds(2) if mode=="2x" else (0,0,*image.size)
    context = image.crop(window)
    draw = ImageDraw.Draw(context)
    scale = 1 if mode=="2x" else max(1, round(max(context.size)/512))
    for px,sx in [(math.floor(x)-2,-1),(math.ceil(x+w)+2,1)]:
        for py,sy in [(math.floor(y)-2,-1),(math.ceil(y+h)+2,1)]:
            a,b = px-window[0],py-window[1]
            draw.line([(a+sx*4*scale,b),(a,b),(a,b+sy*4*scale)],fill="red",width=scale)
    return target,context


class Engine:
    def __init__(self, p, out, result):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        if torch.cuda.mem_get_info()[0] < 4*1024**3:
            raise RuntimeError("Less than 4 GiB free")
        torch.set_num_threads(4)
        torch.manual_seed(17)
        torch.cuda.set_per_process_memory_fraction(.75)
        torch.cuda.reset_peak_memory_stats()
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(p["model"], local_files_only=True, device_map={"":0}, dtype=torch.bfloat16, quantization_config=q, attn_implementation="sdpa").eval()
        self.proc = AutoProcessor.from_pretrained(p["model"],local_files_only=True,min_pixels=4096,max_pixels=262144)
        self.out,self.result,self.calls = out,result,0

    def predict(self, images, vocab, arm, sample, view):
        import torch
        from PIL import Image
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        states = ["U_OUT","U_UNCLEAR","N"]
        aliases = dict(zip(states, {"original":states,"neutral":["S1","S2","S3"],"swapped":["S2","S1","S3"]}[arm]))
        allowed = [aliases.get(c,c) for c in vocab["allowed_ids"]]
        prompt = ('Classify the designated target in image 1; image 2 gives marked context. Dictionary: '+json.dumps(vocab['classes'],ensure_ascii=False)+' Choose a C code only with visual support. U_OUT: clearly a street facility but none of the dictionary classes applies. U_UNCLEAR: insufficient evidence to identify the designated object or determine eligibility. N: clearly a non-research target such as an ordinary car, person, animal or vegetation; do not reject an attached fixture or an overlapping facility. No dictionary match is NOT evidence for N. Output only one JSON field prediction_id.')
        import re
        prompt = re.sub(r'\b(U_OUT|U_UNCLEAR|N)\b', lambda m:aliases[m[0]],prompt)+' Allowed: '+','.join(allowed)
        strings = [json.dumps({"prediction_id":c},separators=(",",":")) for c in allowed]
        tokenizer = self.proc.tokenizer
        seqs = [tokenizer.encode(s,add_special_tokens=False) for s in strings]
        if [tokenizer.decode(s,skip_special_tokens=True) for s in seqs]!=strings or max(map(len,seqs))>=32:
            raise ValueError("Unreachable output")
        resized = []
        for im,low in zip(images,[65536,4096]):
            h,w = smart_resize(im.height,im.width,factor=32,min_pixels=low,max_pixels=262144)
            resized.append(im.resize((w,h),Image.Resampling.BICUBIC))
        content = [{"type":"image","image":im} for im in resized]+[{"type":"text","text":prompt}]
        text = self.proc.apply_chat_template([{"role":"user","content":content}],tokenize=False,add_generation_prompt=True)
        inputs = self.proc(text=[text],images=resized,return_tensors="pt").to("cuda")
        prefix = inputs.input_ids.shape[1]
        eos = tokenizer.eos_token_id
        def mask(_, tokens):
            tail = tokens.tolist()[prefix:]
            return sorted({s[len(tail)] if len(tail)<len(s) else eos for s in seqs if s[:len(tail)]==tail})
        start = time.monotonic()
        with torch.inference_mode():
            output = self.model.generate(**inputs,max_new_tokens=32,do_sample=False,prefix_allowed_tokens_fn=mask,eos_token_id=eos,pad_token_id=eos)
        raw = tokenizer.decode(output[0,prefix:],skip_special_tokens=True)
        reverse = {v:k for k,v in aliases.items()}
        self.calls += 1
        self.result["peak_vram_mb"] = torch.cuda.max_memory_reserved()/1024**2
        record = dict(sample=sample,arm=arm,view=view,raw=raw,seconds=time.monotonic()-start,grids=inputs.image_grid_thw.tolist())
        with (self.out/"requests.jsonl").open("a",encoding="utf8") as f:
            print(json.dumps(record),file=f)
        if raw not in strings:
            raise RuntimeError("Invalid constrained output")
        if self.calls%25==0:
            print(f"{self.calls} requests completed",flush=True)
        code = json.loads(raw)["prediction_id"]
        return reverse.get(code,code)
