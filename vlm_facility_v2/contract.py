"""V2 contract only; no model loading and no modification of v1 outputs."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def vocabulary():return json.loads((ROOT/'vocabulary.json').read_text(encoding='utf8'))
def parse(text):
 try:
  pairs=json.loads(text,object_pairs_hook=lambda p:p)
  if not isinstance(pairs,list) or len(pairs)!=1 or pairs[0][0]!='prediction_id':return None
  value=pairs[0][1]
  if not isinstance(value,str) or value not in vocabulary()['allowed_ids']:return None
  return {'prediction_id':value}
 except (ValueError,TypeError,IndexError):return None
def disposition(raw):
 p=parse(raw)
 if p is None:return {'format_valid':False,'prediction_id':None,'action':'review','retained':True}
 code=p['prediction_id']
 return dict(format_valid=True,prediction_id=code,action='reject' if code=='N' else 'review' if code=='U' else 'keep',retained=code!='N')
def prompt():
 v=vocabulary()
 return ('Identify the designated target, not another object in the context. Image 1 is its crop; image 2 is context with the target marked. '
 'Select exactly one ID from the following dictionary. Do not infer identity from a detector label. '
 +json.dumps(v['classes'],ensure_ascii=False)+'\n'
 'U means an out-of-dictionary facility/object whose eligibility is unclear, or insufficient visual evidence. Retain it for review. '
 'N means confidently no eligible street facility: background texture, shadow, vegetation, building facade alone, person, animal, or ordinary vehicle. '
 'A fixture or sign attached to a building is NOT excluded because it is on a building. A traffic sign, railing, light pole, or other plausible street facility outside the dictionary is U, not N. '
 'If eligible and ineligible objects overlap and target identity is unclear, choose U. Do not force unclear pixels into a known class. '
 'Output only a JSON object with one field prediction_id, whose value is one of '+','.join(v['allowed_ids'])+'. No text, description, confidence or OCR fields.')
def schema():return {'type':'object','properties':{'prediction_id':{'type':'string','enum':vocabulary()['allowed_ids']}},'required':['prediction_id'],'additionalProperties':False}
def allowed_completions():return [json.dumps({'prediction_id':x},separators=(',',':')) for x in vocabulary()['allowed_ids']]
if __name__=='__main__':
 assert parse('{"prediction_id":"C01"}')=={'prediction_id':'C01'}
 for bad in ['{"prediction_id":"C99"}','{"prediction_id":"N","prediction_id":"C01"}','{"prediction_id":"N","decision":"keep"}','```json\n{}\n```','[]','[1]','null','{"prediction_id":null}']:
  assert parse(bad) is None,bad
 assert disposition('broken')['retained']
 assert disposition('{"prediction_id":"U"}')['retained']
 assert not disposition('{"prediction_id":"N"}')['retained']
 assert len(allowed_completions())==15
 print('PASS: 15 choices, strict schema, duplicate/extra fields rejected, failure retained')
