from collections import Counter
from common import *
rows=read(ROOT/'data/manifest.json');reviews=read(ROOT/'data/review_labels.json');ids=[r['id'] for r in rows]
assert len(ids)==len(set(ids))==352
assert Counter(r['split'] for r in rows)=={'S12':52,'S3':300}
assert not ({r['image_id'] for r in rows if r['split']=='S12'} & {r['image_id'] for r in rows if r['split']=='S3'})
assert {r['id'] for r in reviews}==set(ids) and len(reviews)==len(rows)
for r in rows:
 for k in ['crop','context']:assert sha(ROOT/'data'/r[k])==r[k+'_sha256']
for r in reviews:
 assert r['kind'] in ['object','background','uncertain','unreviewed']
 assert r['label'] in LABELS+['unknown','other_object','background','unreviewed']
 if r['reviewed']:
  assert r['kind']!='unreviewed' and r['label']!='unreviewed'
  assert (r['kind']=='background')==(r['label']=='background')
  if r['kind']=='uncertain':assert r['label']=='unknown'
assert parse('{"label":"x","decision":"object","visible_text":"","description":"x"}')
assert parse('not json') is None
assert parse('{"decision":"background"}') is None
for v in VARIANTS:
 assert 'GT' not in prompt(v) and 'confidence' not in prompt(v)
print(json.dumps({'status':'passed','samples':len(rows),'pending_reviews':sum(not r['reviewed'] for r in reviews),'size_counts':dict(Counter(r['size'] for r in rows))}))
