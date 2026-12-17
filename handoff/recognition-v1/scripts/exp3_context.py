from collections import Counter
from PIL import Image
from common import Engine, digest, rate, read, run, save, views
from exp1_pipeline_dedup import overlap


def experiment(p,cfg,out,result):
    """Compare two contexts for the same detector proposals linked to unique annotated instances."""
    first,second = (p["output"]/s for s in ["exp1","exp2"])
    if any(read(d/"result.json")["status"]!="done" for d in (first,second)):
        raise RuntimeError("Incomplete upstream results")
    protocol = read(second/"protocol.json")
    vocab_path = p["development_hidden"]/"vocabulary.json"
    if digest(vocab_path)!=protocol["vocabulary_sha256"]:
        raise ValueError("Vocabulary changed")
    vocab = read(vocab_path)
    filenames = {r["id"]:r["file"] for r in read(first/"cohort.json")}
    pool = []
    used = set()
    # Rank solely by detector score, before accessing predictions from either VLM arm.
    instances = read(first/"instances.json")
    for i in filenames:
        gt = [g for g in instances if g["image_id"]==i]
        for r in read(first/f"candidates_{i}.json"):
            if not gt:
                continue
            hits = overlap(r["bbox"],gt)
            if sum(hits>=.5)!=1:
                continue
            g = gt[int(hits.argmax())]
            if g["gt_id"] in used or g["gt"] not in vocab["allowed_ids"]:
                continue
            used.add(g["gt_id"])
            pool.append(dict(id=r["id"],bbox=r["bbox"],image_id=i,gt_id=g["gt_id"],gt=g["gt"],size=g["size"]))
    selected = [r for r in pool if r["size"]=="small"][:cfg["small_limit"]]+[r for r in pool if r["size"]!="small"][:cfg["control_limit"]]
    if not any(r["size"]=="small" for r in selected) or len(selected)>36 or len(selected)*len(cfg["arms"])>min(72,cfg["max_requests"]):
        raise ValueError("No small paired sample or budget exceeded")
    save(out/"cohort.json",selected)
    engine = Engine(p,out,result)
    for r in selected:
        with Image.open(p["images"]/filenames[r["image_id"]]) as src:
            image = src.convert("RGB")
        r["pred"] = {v:engine.predict(views(image,r["bbox"],v),vocab,protocol["arm"],r["id"],v) for v in cfg["arms"]}
    save(out/"paired.json",selected)
    by_size = {}
    for s in ("small","medium","large"):
        group = [r for r in selected if r["size"]==s]
        table = Counter((r["pred"]["2x"]==r["gt"],r["pred"]["whole"]==r["gt"]) for r in group)
        by_size[s] = dict(n=len(group),gain=table[False,True],loss=table[True,False],
                          both=table[True,True],neither=table[False,False],net=table[False,True]-table[True,False])
    result.update(n_images=len({r["image_id"] for r in selected}),n_instances=len(selected))
    result["internal_metrics"] = dict(paired_by_size=by_size,protocol=protocol,requests=engine.calls)
    result["headline"]["top1_accuracy"] = rate(sum(r["pred"]["whole"]==r["gt"] for r in selected),len(selected))


if __name__=="__main__":
    run("exp3",experiment)
