import json
from collections import Counter
from pathlib import Path

out = Path(__file__).resolve().parent
src = out.parent / "sues_switch_v1"
def read(name):
    return json.loads((src / name).read_text(encoding="utf8"))

def iou(a, b):
    w, h = [max(0, min(a[i+2], b[i+2]) - max(a[i], b[i])) for i in (0, 1)]
    area = lambda box: (box[2]-box[0]) * (box[3]-box[1])
    return w*h / (area(a) + area(b) - w*h)

labels = read("labels.json")
scenes = ["12","52","72","122"]
assert set(labels) == set(scenes)
summary = dict(protocol="B: fixed 150 m, frame 0, paired satellite, frozen 256px boxes", scenes=scenes, retrieval=None, end_to_end=None, models={})
for name in ("cvos", "gageo"):
    rows = read(name+"_results.json")
    assert len(rows) == 8 and {(str(r["scene"]),r["target"]) for r in rows} == {(s,t) for s in scenes for t in (0,1)}
    counts = Counter()
    for r in rows:
        t = r["target"]
        gt = labels[str(r["scene"])]
        own = iou(r["box"],gt[t][1])
        other = iou(r["box"],gt[1-t][1])
        assert abs(own-r["iou"]) < 1e-5
        if own > other:
            outcome = "hit" if own > 0.5 else "extent"
        elif other > own:
            outcome = "wrong"
        else:
            outcome = "unresolved"
        r.update(other_iou=other,outcome=outcome)
        counts[outcome] += 1
    switched = [s for s in scenes if all(r["outcome"]=="hit" for r in rows if str(r["scene"])==s)]
    summary["models"][name] = dict(counts={k:counts[k] for k in ("hit","extent","wrong","unresolved")},strict_scenes=switched,strict_rate=len(switched)/4,rows=rows)
(out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
for name,m in summary["models"].items():
    print(name,m["counts"],m["strict_scenes"],[(r["scene"],r["target"],round(r["other_iou"],3)) for r in m["rows"]])
