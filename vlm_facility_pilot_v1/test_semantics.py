"""Regression checks for duplicate candidates and one-to-one instance counting."""
import ast
from common import *
code=(ROOT/'evaluate.py').read_text(encoding='utf-8');namespace={'normalize':normalize,'LABELS':LABELS}
for node in ast.parse(code).body:
 if isinstance(node,ast.FunctionDef) and node.name in ['iou','matched']:exec(compile(ast.get_source_segment(code,node),'evaluate.py','exec'),namespace)
namespace['gt']={'annotations':[{'id':1,'image_id':0,'category_id':0,'bbox':[0,0,10,10]},{'id':2,'image_id':0,'category_id':0,'bbox':[30,0,10,10]}]}
namespace['rows']={'a':{'image_id':0,'bbox':[0,0,10,10]},'b':{'image_id':0,'bbox':[0,0,10,10]},'c':{'image_id':0,'bbox':[30,0,10,10]}}
pred=[{'id':i,'parsed':{'label':'street lamp'}} for i in ['a','b','c']]
assert namespace['matched'](pred[:2])=={1},'Duplicates must not inflate instance recall'
assert namespace['matched'](pred)=={1,2}
pred[2]['parsed']['label']='mailbox'
assert namespace['matched'](pred,True)=={1}
assert namespace['matched'](pred)=={1,2}
assert parse('```json\n{}\n```') is None
assert normalize('street lamp')=='street_light'
assert normalize('traffic light') is None
print('PASS: duplicate boxes, maximum one-to-one matching, class-aware matching, conservative parsing/alias policy')
