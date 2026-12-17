import json,hashlib
from pathlib import Path
from collections import Counter
from contract import ROOT,prompt,schema,allowed_completions
base=ROOT.parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(n,v):(ROOT/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
names=['street_light','junction_box','trash_can','fire_hydrant','manhole','catch_basin','utility_pole','store_sign','cctv_camera','bench','mailbox','bike_rack','information_sign']
ch=['路灯灯具','接线箱/电气柜','垃圾桶','消防栓','井盖','雨水口/排水格栅','公用线缆杆','店铺招牌','监控摄像头','长椅','邮箱/邮筒','自行车架','公共信息标志']
defs=['Street-light luminaire, not its bare support pole or traffic signal.','Electrical connection/utility cabinet; not a mailbox or waste bin.','Container for discarded waste.','Firefighting water outlet.','Cover of an underground access opening.','Storm-water inlet or drainage grate; not an access cover.','Pole supporting utility cables; a bare lamp/traffic-sign pole is outside this class.','Sign identifying a store/business; not every readable word or arbitrary logo.','Surveillance camera; not a traffic light.','Public seating bench.','Postal collection or delivery box.','Structure for parking/securing bicycles; not the bicycle itself.','Public information sign; this pilot excludes traffic-control/warning signs and shop signs. Taxonomy conflicts must be reviewed.']
classes=[dict(id=f'C{i+1:02d}',name=n,chinese=ch[i],definition=defs[i],split='seen' if i<8 else 'novel',vistas_category_id=i) for i,n in enumerate(names)]
save('vocabulary.json',dict(version='facility-v2.0-20261124',classes=classes,allowed_ids=[r['id'] for r in classes]+['U','N'],special={'U':'unknown, out of dictionary or insufficient evidence; retain','N':'confidently excluded target; reject'},exclusions=['background texture','shadow','vegetation','building facade alone','person','animal','ordinary vehicle'],out_of_dictionary_keep_examples=['railing','traffic control sign','bare lighting pole','unknown attached facility']))
save('output_schema.json',schema());save('allowed_completions.json',allowed_completions());(ROOT/'prompt.txt').write_text(prompt(),encoding='utf8')
b=read(base/'vlm_audit_20261124/bundle.json');checks={r['id']:r for r in read(base/'vlm_review_samples_20261124/spotcheck.json')};meta={r['id']:r for r in b['manifest']};rows=[]
for old in b['reviews']:
 m=meta[old['id']];check=checks.get(old['id']);conflict=m['gt_label'] is not None and old['kind']=='object' and old['label']!=m['gt_label']
 suggested=f'C{names.index(old["label"])+1:02d}' if old['label'] in names else 'N' if old['kind']=='background' else 'U'
 needs=conflict or bool(check and check['assessment']!='supported_from_supplied_images')
 if check and check['assessment']=='insufficient_input_evidence':suggested='U'
 rows.append(dict(id=old['id'],split=m['split'],dataset_gt_label=m['gt_label'],dataset_matched_gt=m['matched_gt'],ds_review=old,review_source='DS agent visual review; not independent human gold',suggested_prediction_id=suggested,v2_label_status='needs_adjudication' if needs else 'provisional_agent_label',visibility_for_input='unreadable' if old['kind']=='uncertain' else 'needs_review',evidence_scope='crop_and_2x_context',spotcheck=check,definition_conflict=conflict,physical_label_verified=False))
save('labels_v2_provisional.json',rows)
save('label_audit.json',dict(total=len(rows),suggested_counts=dict(Counter(r['suggested_prediction_id'] for r in rows)),status_counts=dict(Counter(r['v2_label_status'] for r in rows)),note='Not a new gold standard. No original DS labels, GT or v1 outputs overwritten. Full-image-supported physical GT stays separate from input visibility.',sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [base/'vlm_audit_20261124/bundle.json',base/'vlm_review_samples_20261124/spotcheck.json']}))
print(json.dumps(read(ROOT/'label_audit.json')['status_counts']))
