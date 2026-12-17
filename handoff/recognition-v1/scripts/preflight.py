"""Verify frozen joins and input availability without loading a model or using CUDA."""
from pathlib import Path
from PIL import Image
from common import ROOT, digest, paths, read
from exp1_pipeline_dedup import SOURCE_HASHES


def main():
    import jsonschema
    jsonschema.Draft202012Validator.check_schema(read(ROOT/"results_schema.json"))
    p = paths()
    missing = set(read(ROOT/"configs/paths.example.json"))-set(p)
    if missing:
        raise ValueError(f"Fill path placeholders: {sorted(missing)}")
    for k,path in p.items():
        if k!="output" and not path.exists():
            raise FileNotFoundError(f"{k}: {path}")
    if any((p["output"]/s).exists() for s in ("exp1","exp2","exp3")):
        raise FileExistsError("Choose a fresh output root")
    model = p["model"]
    if not (model/"config.json").is_file() or not any(model.glob("*.safetensors")):
        raise ValueError("Missing local model config or shards")
    for key,expected in zip(["pred_a","pred_b"],SOURCE_HASHES):
        if digest(p[key])!=expected:
            raise ValueError(f"Prediction cache hash mismatch: {key}")
    dev = read(p["detector_manifest"])["dev"]
    meta = {r["id"]:r for r in read(p["panoptic"])["images"]}
    for i in read(ROOT/"configs/exp1.json")["image_ids"]:
        f = p["images"]/meta[dev[i]]["file_name"]
        with Image.open(f) as image:
            image.verify()
    root = p["development_hidden"]
    vocab = read(root/"vocabulary.json")
    all_ids = set(read(p["vocabulary_all"])["allowed_ids"])
    if all_ids-set(vocab["allowed_ids"])!={"C04","C09","C12"}:
        raise ValueError("Hidden vocabulary differs from V3")
    rows = read(root/"data/manifest.json")
    audits = {r["id"]:r for r in read(p["review"]) if r["split"]=="development"}
    if not audits:
        raise ValueError("Missing development review")
    for r in rows:
        for k in ("crop","2x"):
            file = root/r["inputs"][k]["path"]
            if not file.is_file():
                raise FileNotFoundError(file)
    print(f"Verified original caches, image joins and crop availability for {len(rows)} development records.")


if __name__=="__main__":
    main()
