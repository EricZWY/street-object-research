from common import *
table=[]
for variant in VARIANTS:
 run=ROOT/'runs'/f'S12_{variant}_v1'
 if not (run/'metrics.json').exists():raise RuntimeError('Missing evaluation: '+str(run))
 m=read(run/'metrics.json');status=read(run/'status.json')
 if status.get('status')!='completed' or m['completed']!=52:raise RuntimeError('Incomplete run: '+variant)
 all_=m['conditional_instances']['all'];other=m['conditional_instances']
 table.append(dict(variant=variant,valid_json=m['valid_json'],requests=m['completed'],pending_review=m['pending_review'],baseline_instances=all_['baseline_matched'],retained_instances=all_['retained_matched'],correct_instances=all_['class_correct_matched'],small=other['small'],novel=other['novel'],reviewed_objects=m['reviewed_objects'],reviewed_objects_retained=m['reviewed_objects_retained'],background=m['reviewed_background'],background_removed=m['reviewed_background_removed'],mean_seconds=m['mean_seconds']))
write(ROOT/'runs/S12_comparison.json',table)
lines=['# S1/S2 paired comparison','','Conditional sampled-instance metrics, not full-scene recall. No automatic S3 selection.','|variant|valid JSON|pending labels|baseline instances|retained|class correct|mean seconds|','|---|---:|---:|---:|---:|---:|---:|']
for r in table:lines.append(f"|{r['variant']}|{r['valid_json']}/52|{r['pending_review']}|{r['baseline_instances']}|{r['retained_instances']}|{r['correct_instances']}|{r['mean_seconds']:.2f}|")
lines+=['','Review raw outputs and unmapped_labels before drawing conclusions; manual review must precede selection.','Small/novel counts and background results are in S12_comparison.json.']
(ROOT/'runs/S12_comparison.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
