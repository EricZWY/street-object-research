import argparse,math,html
from common import *
ap=argparse.ArgumentParser();ap.add_argument('--run-name',required=True);args=ap.parse_args();run=ROOT/'runs'/args.run_name
params=read(run/'parameters.json');rows={r['id']:r for r in read(ROOT/'data/manifest.json')};reviews={r['id']:r for r in read(ROOT/'data/review_labels.json')}
preds=[read(p) for p in sorted((run/'predictions').glob('*.json'))];gt=read(ROOT/'data/ground_truth.json');truth={g['id']:g for g in gt['annotations']}
def iou(a,b):
 x,y,w,h=a;u,v,s,t=b;inter=max(0,min(x+w,u+s)-max(x,u))*max(0,min(y+h,v+t)-max(y,v));return inter/(w*h+s*t-inter+1e-9)
def matched(pp,aware=False):
 # Augmenting-path maximum bipartite matching, globally within each image.
 edges={}
 for p in pp:
  r=rows[p['id']];label=normalize(p['parsed']['label']) if p.get('parsed') else None
  edges[p['id']]=[g['id'] for g in gt['annotations'] if g['image_id']==r['image_id'] and iou(r['bbox'],g['bbox'])>=.5 and (not aware or label==LABELS[g['category_id']])]
 owner={}
 def visit(pid,seen):
  for gid in edges[pid]:
   if gid in seen:continue
   seen.add(gid)
   if gid not in owner or visit(owner[gid],seen):owner[gid]=pid;return True
  return False
 for pid in edges:visit(pid,set())
 return set(owner)
base=matched(preds);kept=[p for p in preds if p['retained']];ret=matched(kept);correct=matched(kept,True)
# Count-based conditional recall avoids pretending sampled proposals cover the full scene.
def groups(ids):
 return {name:sum(test(truth[g]) for g in ids) for name,test in [('all',lambda g:True),('seen',lambda g:g['category_id']<8),('novel',lambda g:g['category_id']>=8)]+[(s,lambda g,s=s:size_bin(g['bbox'])==s) for s in ['small','medium','large']]}
b,r,c=groups(base),groups(ret),groups(correct)
reviewed=[p for p in preds if reviews[p['id']]['reviewed']]
objects=[p for p in reviewed if reviews[p['id']]['kind']=='object'];background=[p for p in reviewed if reviews[p['id']]['kind']=='background']
metric=dict(completed=len(preds),expected=len(params['sample_ids']),valid_json=sum(p['valid_json'] for p in preds),reviewed=len(reviewed),pending_review=len(preds)-len(reviewed),reviewed_objects=len(objects),reviewed_objects_retained=sum(p['retained'] for p in objects),reviewed_background=len(background),reviewed_background_removed=sum(not p['retained'] for p in background),candidate_label_correct=sum(p.get('parsed') is not None and normalize(p['parsed']['label'])==reviews[p['id']]['label'] for p in objects if reviews[p['id']]['label'] in LABELS),candidate_label_denominator=sum(reviews[p['id']]['label'] in LABELS for p in objects),conditional_instances={g:dict(baseline_matched=b[g],retained_matched=r[g],class_correct_matched=c[g],retention=r[g]/b[g] if b[g] else None,class_correct_conditional=c[g]/b[g] if b[g] else None) for g in b},mean_seconds=sum(p['seconds'] for p in preds)/len(preds) if preds else None,unmapped_labels=sorted({p['parsed']['label'] for p in preds if p.get('parsed') and normalize(p['parsed']['label']) is None}),note='Sampled proposal conditional metrics, NOT full-scene recall. GT matching is automatic; manual reviewed candidate metrics separate. Small strata can vary with max-matching ties. Free-label synonyms use fixed conservative alias map; unmapped outputs need blinded adjudication. Invalid JSON retained, never silently discarded.')
metric['candidate_label_correct']=sum(p['retained'] and p.get('parsed') is not None and normalize(p['parsed']['label'])==reviews[p['id']]['label'] for p in objects if reviews[p['id']]['label'] in LABELS)
metric['reviewed_other_objects'] = sum(reviews[p['id']]['label']=='other_object' for p in objects)
metric['reviewed_other_objects_removed'] = sum(reviews[p['id']]['label']=='other_object' and not p['retained'] for p in objects)
metric['per_class_conditional']={LABELS[i]:{'baseline':sum(truth[g]['category_id']==i for g in base),'retained':sum(truth[g]['category_id']==i for g in ret),'correct':sum(truth[g]['category_id']==i for g in correct)} for i in range(13)}
write(run/'metrics.json',metric)
cards=[]
for p in preds:
 row=rows[p['id']];cards.append(f"<article><h3>{p['id']}</h3><img src='../../data/{row['crop']}'><img src='../../data/{row['context']}'><pre>{html.escape(p['raw'])}</pre><p>GT suggestion: {row['gt_label']} | reviewed: {reviews[p['id']]['reviewed']}</p></article>")
(run/'visual_results.html').write_text('<meta charset="utf-8"><style>article{border:1px solid #ccc;padding:12px;margin:12px}img{max-width:320px;max-height:220px}pre{white-space:pre-wrap}</style>'+''.join(cards),encoding='utf-8')
(run/'report.md').write_text('# VLM pilot '+args.run_name+'\n\nConditional sample evaluation; not full-scene recall. Pending manual labels are not background.\n\n```json\n'+json.dumps(metric,ensure_ascii=False,indent=2)+'\n```\n',encoding='utf-8')
print(json.dumps(metric,indent=2))
