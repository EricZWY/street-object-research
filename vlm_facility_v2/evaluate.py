"""Fixed sampled-proposal conditional recall; never full-scene recall."""
import argparse,html
from run_experiment import ROOT,read,write
from contract import vocabulary
def iou(a,b):
 x,y,w,h=a;u,v,s,t=b;q=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v));return q/(w*h+s*t-q+1e-9)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--group',required=True);a=ap.parse_args();run=ROOT/'runs'/a.group
 params=read(run/'parameters.json');rows={r['id']:r for r in read(ROOT/'data/manifest.json')};gt=read(ROOT/'data/ground_truth.json')['annotations'];labels={r['id']:r for r in read(ROOT/'labels_v2_provisional.json')}
 preds={p.stem:read(p) for p in sorted((run/'predictions').glob('*.json'))};assert set(preds)==set(params['sample_ids']),'Incomplete run cannot report final metrics'
 def match(ids,aware=False,condition=lambda g:True):
  edges={i:[g['id'] for g in gt if condition(g) and g['image_id']==rows[i]['image_id'] and iou(rows[i]['bbox'],g['bbox'])>=.5 and (not aware or preds[i]['prediction_id']==f'C{g["category_id"]+1:02d}')] for i in ids};owner={}
  def visit(i,seen):
   for g in edges[i]:
    if g in seen:continue
    seen.add(g)
    if g not in owner or visit(owner[g],seen):owner[g]=i;return True
   return False
  for i in edges:visit(i,set())
  return len(owner)
 conditions={'all':lambda g:True,'seen':lambda g:g['category_id']<8,'novel':lambda g:g['category_id']>=8,'small':lambda g:g['bbox'][2]*g['bbox'][3]<1024,'medium':lambda g:1024<=g['bbox'][2]*g['bbox'][3]<9216,'large':lambda g:g['bbox'][2]*g['bbox'][3]>=9216}
 conditions.update({c['name']:(lambda g,i=i:g['category_id']==i) for i,c in enumerate(vocabulary()['classes'])})
 kept=[i for i,p in preds.items() if p['retained']];metrics={}
 for name,condition in conditions.items():
  b=match(preds,condition=condition);r=match(kept,condition=condition);c=match(kept,True,condition)
  metrics[name]=dict(baseline=b,retained=r,correct=c,conditional_recall=c/b if b else None,conditional_retention=r/b if b else None)
 def audit(code):
  pp=[p for i,p in preds.items() if labels[i]['suggested_prediction_id']==code and labels[i]['v2_label_status']=='provisional_agent_label']
  return dict(total=len(pp),output_N=sum(p['prediction_id']=='N' for p in pp),agreement=sum(p['prediction_id']==code for p in pp))
 summary=dict(group=a.group,total=len(preds),format_valid=sum(p['format_valid'] for p in preds.values()),unknown=sum(p['prediction_id']=='U' for p in preds.values()),rejected=sum(not p['retained'] for p in preds.values()),conditional_instances=metrics,provisional_label_audit={c:audit(c) for c in vocabulary()['allowed_ids']},pending_adjudication=[i for i in preds if labels[i]['v2_label_status']=='needs_adjudication'],known_GT_candidate_output_N=sum(rows[i]['matched_gt'] is not None and p['prediction_id']=='N' for i,p in preds.items()),mean_seconds=sum(p['seconds'] for p in preds.values())/len(preds),peak_reserved_mib=max(p['peak_reserved_mib'] for p in preds.values()),mean_visual_tokens=sum(sum(p['visual_tokens']) for p in preds.values())/len(preds),note='Fixed sampled-proposal conditional recall at IoU .5, not scene recall. Each stratum matched separately. Provisional agent labels are not human gold; U conflates unknown and insufficient evidence. E0 is integration-only.')
 write(run/'metrics.json',summary)
 cards=[]
 for i,p in preds.items():
  pics=''.join(f'<img src="../../{x["path"]}">' for x in p['inputs'])
  cards.append(f'<article><h3>{i}</h3>{pics}<p>GT: {rows[i]["gt_label"]}; provisional: {labels[i]["suggested_prediction_id"]}; output: {html.escape(p["raw"])}</p><p>tokens: {p["visual_tokens"]}</p></article>')
 (run/'visual_results.html').write_text('<meta charset="utf-8"><style>article{border:1px solid #aaa;padding:12px;margin:12px}img{max-width:500px;max-height:320px;image-rendering:auto}</style>'+''.join(cards),encoding='utf8')
 text=f'# {a.group}\n\nConditional recall of sampled proposals; not full-scene recall.\n\n| Parameter | Value |\n|---|---|\n'
 for k in ['batch_size','target_min_pixels','context_min_pixels','max_pixels','context','quantization','compute_dtype','max_new_tokens','seed']:text+=f'| {k} | {params[k]} |\n'
 text+='\nNo training; epochs not applicable. Full parameters and hashes: parameters.json.\n\n| Stratum | Baseline GT | Correct | Retained |\n|---|---:|---:|---:|\n'
 for k,m in metrics.items():text+=f'| {k} | {m["baseline"]} | {m["correct"]} | {m["retained"]} |\n'
 text+='\nResearch role: select a low-memory VLM filtering input that protects candidate recall. This pilot does not establish open-world generalization or geolocation accuracy. Agent labels and unreadable inputs require separate adjudication.\n'
 (run/'report.md').write_text(text,encoding='utf8');print(summary)
if __name__=='__main__':main()
