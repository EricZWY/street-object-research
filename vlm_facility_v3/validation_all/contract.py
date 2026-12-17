import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def vocabulary():return json.loads((ROOT/'vocabulary.json').read_text(encoding='utf8'))
def allowed_completions():return [json.dumps({'prediction_id':c},separators=(',',':')) for c in vocabulary()['allowed_ids']]
def prompt():return 'Classify the designated target in image 1; image 2 gives marked context. Dictionary: '+json.dumps(vocabulary()['classes'],ensure_ascii=False)+' Choose a C code only with visual support. U_OUT: clearly a street facility but none of the dictionary classes applies. U_UNCLEAR: insufficient evidence to identify the designated object or determine eligibility. N: clearly a non-research target such as an ordinary car, person, animal or vegetation; do not reject an attached fixture or an overlapping facility. No dictionary match is NOT evidence for N. Output only one JSON field prediction_id. Allowed: '+','.join(vocabulary()['allowed_ids'])
def disposition(raw):
 try:
  pairs=json.loads(raw,object_pairs_hook=lambda p:p);code=pairs[0][1];valid=len(pairs)==1 and pairs[0][0]=='prediction_id' and code in vocabulary()['allowed_ids']
 except Exception:code=None;valid=False
 return dict(format_valid=valid,prediction_id=code if valid else None,action='reject' if valid and code=='N' else 'review' if not valid or code.startswith('U_') else 'keep',retained=not(valid and code=='N'))
