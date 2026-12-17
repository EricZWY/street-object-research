import json,argparse,html
from pathlib import Path
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
a=argparse.ArgumentParser();a.add_argument('condition',choices=['development_all','development_hidden','validation_all','validation_hidden','smoke']);a=a.parse_args();P=R/a.condition;rows=read(P/'data/manifest.json');run=P/'runs/E3';pred={p.stem:read(p) for p in (run/'predictions').glob('*.json')};assert set(pred)=={r['id'] for r in rows}
vocab=read(P/'vocabulary.json');known={c['id'] for c in vocab['classes']};review={r['id']:r for r in read(R/'review_template.json')};out={'condition':a.condition,'n':len(rows),'format_valid':sum(p['format_valid'] for p in pred.values()),'by_physical_class':{},'reviewed_visibility':{},'note':'GT crop classification, not detector recall. Dataset physical labels provisional until eligibility review. U_UNCLEAR is not automatically correct on tiny images.'}
for code in sorted({r['physical_code'] for r in rows}):
 rr=[r for r in rows if r['physical_code']==code];target=code if code in known or code=='N' else 'U_OUT'
 out['by_physical_class'][code]={'n':len(rr),'expected_if_recognizable':target,'output_counts':{c:sum(pred[r['id']]['prediction_id']==c for r in rr) for c in vocab['allowed_ids']},'by_size':{s:{'n':sum(r['size']==s for r in rr),'expected_output':sum(r['size']==s and pred[r['id']]['prediction_id']==target for r in rr)} for s in ['small','medium','large']}}
for visibility in ['clear','partial','unreadable','pending']:
 rr=[r for r in rows if review[r['id']]['visibility']==visibility];out['reviewed_visibility'][visibility]={'n':len(rr),'U_UNCLEAR':sum(pred[r['id']]['prediction_id']=='U_UNCLEAR' for r in rr)}
(run/'metrics_v3.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
cards=[]
for r in rows:
 p=pred[r['id']];cards.append(f'<article><h3>{r["id"]}</h3><p>GT {r["physical_code"]}; output {p["prediction_id"]}; size {r["size"]}; visibility {review[r["id"]]["visibility"]}</p>'+''.join(f'<img src="../../{v["path"]}">' for v in r['inputs'].values())+'</article>')
(run/'visual_results.html').write_text('<meta charset="utf-8"><style>img{max-width:500px;max-height:300px}article{border:1px solid #aaa;margin:16px;padding:10px}</style>'+''.join(cards),encoding='utf8');print(json.dumps(out,ensure_ascii=False))
