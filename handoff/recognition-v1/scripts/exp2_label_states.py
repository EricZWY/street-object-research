from collections import Counter, defaultdict
from PIL import Image
from common import Engine, digest, rate, read, run, save


def experiment(p,cfg,out,result):
    """Compare three equivalent output encodings on identical reviewed development inputs."""
    root = p["development_hidden"]
    vocab = read(root/"vocabulary.json")
    rows = read(root/"data/manifest.json")
    review = {r["id"]:r for r in read(p["review"]) if r["split"]=="development"}
    groups = defaultdict(list)
    for row in sorted(rows,key=lambda r:r["id"]):
        audit = review.get(row["id"],{})
        vis = audit.get("visibility")
        if vis not in ("clear","unreadable"):
            continue
        code = row["physical_code"]
        group = ("unclear" if vis=="unreadable" else "negative" if code=="N" else
                 "known" if code in vocab["allowed_ids"] else "hidden")
        groups[group].append(row)
    selected = []
    for g in ["known","hidden","negative","unclear"]:
        selected.extend((g,r) for r in groups[g][:cfg["per_stratum"]])
    if len(selected)<24 or len(selected)>36 or len(selected)*len(cfg["arms"])>min(108,cfg["max_requests"]) or min(map(len,[groups[g] for g in ["known","hidden","negative","unclear"]]))<1:
        raise ValueError("Insufficient strata or budget exceeded")
    save(out/"cohort.json",[(g,r["id"]) for g,r in selected])
    engine = Engine(p,out,result)
    paired = []
    for group,row in selected:
        ims = []
        for k in ("crop","2x"):
            src = row["inputs"][k]
            file = root/src["path"]
            if digest(file)!=src["sha256"]:
                raise ValueError(f"Input hash mismatch: {file.name}")
            with Image.open(file) as im:
                ims.append(im.convert("RGB"))
        preds = {arm:engine.predict(ims,vocab,arm,row["id"],"2x") for arm in cfg["arms"]}
        paired.append(dict(id=row["id"],image_id=row["image_id"],physical=row["physical_code"],group=group,
                           visibility=review[row["id"]]["visibility"],reviewer=review[row["id"]].get("reviewer"),pred=preds))
    save(out/"paired.json",paired)
    metrics = {}
    for arm in cfg["arms"]:
        confusion = Counter((r["group"],r["pred"][arm]) for r in paired)
        def count(group, predicate):
            return sum(r["group"]==group and predicate(r) for r in paired)
        known_out = count("known",lambda r:r["pred"][arm]=="U_OUT")
        hidden_out = count("hidden",lambda r:r["pred"][arm]=="U_OUT")
        unclear = count("unclear",lambda r:r["pred"][arm]=="U_UNCLEAR")
        negative = count("negative",lambda r:r["pred"][arm]=="N")
        named = count("known",lambda r:r["pred"][arm]==r["physical"])
        nonknown = [r for r in paired if r["physical"] not in vocab["allowed_ids"] or r["physical"]=="N"]
        false_known = sum(r["pred"][arm].startswith("C") for r in nonknown)
        human = [r for r in paired if str(r["reviewer"]).lower().startswith("human:")]
        metrics[arm] = dict(confusion={f"{g}/{k}":n for (g,k),n in confusion.items()},known_out=known_out,
            hidden_out=hidden_out,unclear_proxy_hits=unclear,correct_negative=negative,known_named=named,
            false_known_rate=rate(false_known,len(nonknown)),false_known_counts=[false_known,len(nonknown)],
            unclear_vs_visibility_agreement=rate(sum((r["visibility"]=="unreadable")==(r["pred"][arm]=="U_UNCLEAR") for r in paired),len(paired)),
            human_agreement=rate(sum((r["visibility"]=="unreadable")==(r["pred"][arm]=="U_UNCLEAR") for r in human),len(human)),human_n=len(human))
    original = metrics["original"]
    eligible = [a for a,m in metrics.items() if m["hidden_out"]>=original["hidden_out"] and m["known_named"]>=original["known_named"] and m["correct_negative"]>=original["correct_negative"]]
    chosen = min(eligible,key=lambda a:(metrics[a]["known_out"],-metrics[a]["unclear_proxy_hits"],cfg["arms"].index(a)))
    save(out/"protocol.json",dict(arm=chosen,vocabulary_sha256=digest(root/"vocabulary.json")))
    result.update(n_images=len({r["image_id"] for r in paired}),n_instances=len(paired))
    result["internal_metrics"] = dict(strata=dict(Counter(r["group"] for r in paired)),arms=metrics,selected=chosen)
    result["headline"]["false_known_rate"] = metrics[chosen]["false_known_rate"]
    known = [r for r in paired if r["physical"].startswith("C") and r["physical"] in vocab["allowed_ids"]]
    result["headline"]["top1_accuracy"] = rate(sum(r["pred"][chosen]==r["physical"] for r in known),len(known))
    result["internal_metrics"]["top1_denominator"] = len(known)


if __name__=="__main__":
    run("exp2",experiment)
