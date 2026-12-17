from collections import Counter
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from PIL import Image
from common import Engine, digest, rate, read, run, save, views

SOURCE_HASHES = ["eb873519fbabfe332f03c78a55eb5ab4bff555c97a7884c2c96cf7d97cda63cd",
                 "f625a1b686dff0ce77bbe255e2e436c636e3255bef4b0756f2753d8c1881e313"]


def overlap(box, rows):
    b = np.asarray([r["bbox"] for r in rows],dtype=float).reshape(-1,4)
    a = np.asarray(box)
    sides = np.maximum(0,np.minimum(a[:2]+a[2:],b[:,:2]+b[:,2:])-np.maximum(a[:2],b[:,:2]))
    inter = sides.prod(axis=1)
    return inter/(a[2]*a[3]+b[:,2]*b[:,3]-inter)


def match(edges):
    if not edges.size:
        return [-1]*len(edges)
    return maximum_bipartite_matching(csr_matrix(edges),perm_type="column").tolist()


def evaluate(gt, pred, cfg):
    n = len(pred)
    edges = np.array([overlap(g["bbox"],pred)>=cfg["iou"] for g in gt],dtype=bool).reshape(len(gt),n)
    codes = np.array([r["code"] for r in pred],dtype=str)
    correct = edges & (np.array([g["code"] for g in gt],dtype=str)[:,None]==codes)
    shadow = codes!="N"
    kept = shadow.copy()
    for j,r in enumerate(pred):
        if not kept[j] or not r["code"].startswith("C"):
            continue
        later = np.flatnonzero(kept & (codes==r["code"]) & (np.arange(n)>j))
        suppressed = overlap(r["bbox"],[pred[k] for k in later])>=cfg["dedup_iou"]
        kept[later[suppressed]] = False
    stages = {}
    for key,mask in [("raw",np.ones(n,dtype=bool)),("shadow",shadow),("dedup",kept)]:
        valid = correct & mask
        hits = match(valid)
        used = set(hits)-{-1}
        assignments = {j:gt[i]["id"] for i,j in enumerate(hits) if j>=0}
        for j,r in enumerate(pred):
            r.setdefault("stage",{})[key] = dict(retained=bool(mask[j]),matched_gt=assignments.get(j),
                                                duplicate=bool(valid[:,j].any() and j not in used))
        stages[key] = dict(outputs=int(mask.sum()),covered=sum(j>=0 for j in match(edges & mask)),
                           correct=len(used),duplicates=int(valid.any(axis=0).sum())-len(used))
    cover,raw,final = match(edges),match(correct),match(correct & kept)
    instances = []
    for i,g in enumerate(gt):
        j = final[i] if final[i]>=0 else raw[i] if raw[i]>=0 else cover[i]
        area = g["bbox"][2]*g["bbox"][3]
        instances.append(dict(gt_id=g["id"],image_id=g["image_id"],gt=g["code"],bbox=g["bbox"],
            size="small" if area<1024 else "medium" if area<9216 else "large",
            covered=cover[i]>=0,correct_raw=raw[i]>=0,final_correct=final[i]>=0,
            candidate=pred[j]["id"] if j>=0 else None,predicted=pred[j]["code"] if j>=0 else None,
            retained=bool(j>=0 and kept[j]),multiple_correct=int(correct[i].sum())>1))
    for j,r in enumerate(pred):
        r["retained"] = bool(kept[j])
    return stages,instances


def experiment(p,cfg,out,result):
    """Evaluate complete cached A+B candidates on the first two through six dev images."""
    for key,expected in (("detector_manifest","c52a4df3ba151bcb54c099a142872dbd79ba0551d9468431c2b9f1f1e790514d"),("coco","f46ee29679375b7646c3a63f647d5e3582f3392ad64737d0b32740f018086bd7")):
        if digest(p[key])!=expected:
            raise ValueError(f"Original dev mapping or ground truth changed: {key}")
    coco = read(p["coco"])
    dev = read(p["detector_manifest"])["dev"]
    vocab = read(p["vocabulary_all"])
    lookup = {r["vistas_category_id"]:r["id"] for r in vocab["classes"]}
    meta = {r["id"]:r for r in read(p["panoptic"])["images"]}
    ids = cfg["image_ids"]
    if not (2<=len(ids)<=6 and len(ids)==len(set(ids)) and len(dev)==56 and len(coco["annotations"])==844):
        raise ValueError("Invalid cohort or GT baseline")
    pools = {i:[] for i in ids}
    for key,expected in zip(["pred_a","pred_b"],SOURCE_HASHES):
        if digest(p[key])!=expected:
            raise ValueError(f"Wrong original prediction cache: {key}")
        data = read(p[key])
        for i in ids:
            rows = sorted((r for r in data if r["image_id"]==i and r["score"]>=cfg["confidence"]),key=lambda r:-r["score"])[:cfg["quota"]]
            pools[i].extend(dict(id=f"{i}_{key}_{j}",bbox=r["bbox"],score=r["score"]) for j,r in enumerate(rows))
    imeta = {r["id"]:r for r in coco["images"]}
    for i in ids:
        with Image.open(p["images"]/meta[dev[i]]["file_name"]) as im:
            if im.size!=(imeta[i]["width"],imeta[i]["height"]):
                raise ValueError(f"Image join mismatch {i}")
    save(out/"cohort.json",[dict(id=i,file=meta[dev[i]]["file_name"],count=len(pools[i])) for i in ids])
    totals = {s:Counter() for s in ["raw","shadow","dedup"]}
    instances = []
    start = time.monotonic()
    engine = Engine(p,out,result)
    for done,i in enumerate(ids,1):
        gt = [dict(g,code=lookup[g["category_id"]]) for g in coco["annotations"] if g["image_id"]==i]
        pred = sorted(pools[i],key=lambda r:-r["score"])
        with Image.open(p["images"]/meta[dev[i]]["file_name"]) as src:
            im = src.convert("RGB")
        for index,r in enumerate(pred,1):
            if time.monotonic()-start>=cfg["budget_hours"]*3600:
                raise RuntimeError("exp1 wall-clock budget reached")
            r["code"] = engine.predict(views(im,r["bbox"],"2x"),vocab,"original",r["id"],"2x")
            if index%50==0 or index==len(pred):
                remaining = sum(len(pools[k]) for k in ids)-engine.calls
                eta = remaining*(time.monotonic()-start)/engine.calls
                print(f"image {done}/{len(ids)} candidates {index}/{len(pred)}; projected remaining {eta/60:.1f} min",flush=True)
        stages,rows = evaluate(gt,pred,cfg)
        save(out/f"candidates_{i}.json",pred)
        for s,counts in stages.items():
            totals[s].update(counts)
        instances.extend(rows)
        save(out/"instances.json",instances)
        result.update(n_images=done,n_instances=len(instances))
        small = [g for g in instances if g["size"]=="small"]
        result["headline"].update(instance_recall_correct_category=rate(totals["dedup"]["correct"],len(instances)),
                                  small_object_recall=rate(sum(g["final_correct"] for g in small),len(small)))
        result["internal_metrics"] = dict(stages=totals,by_size={s:dict(total=len(group),correct=sum(g["final_correct"] for g in group)) for s in ["small","medium","large"] if (group:=[g for g in instances if g["size"]==s])})
        result["stage_losses"] = dict(missed=len(instances)-totals["raw"]["covered"],
            covered_without_correct=totals["raw"]["covered"]-totals["raw"]["correct"],
            shadow_coverage_loss=totals["raw"]["covered"]-totals["shadow"]["covered"],
            shadow_correct_loss=totals["raw"]["correct"]-totals["shadow"]["correct"],
            dedup_correct_loss=totals["shadow"]["correct"]-totals["dedup"]["correct"])
        if done==2:
            projected = (time.monotonic()-start)*sum(map(len,pools.values()))/max(1,engine.calls)
            save(out/"pilot.json",dict(measured_requests=engine.calls,projected_seconds=projected,stages=totals))
            if projected>cfg["budget_hours"]*3600 and done<len(ids):
                raise RuntimeError("Pilot projects beyond budget; retain two-image results")


if __name__=="__main__":
    run("exp1",experiment)
