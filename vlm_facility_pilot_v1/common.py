import hashlib,json,re
from pathlib import Path

ROOT=Path(__file__).resolve().parent
LABELS=['street_light','junction_box','trash_can','fire_hydrant','manhole','catch_basin','utility_pole','store_sign','cctv_camera','bench','mailbox','bike_rack','information_sign']
DEFINITIONS={
 'street_light':'a fixture that illuminates the street, not a traffic signal',
 'junction_box':'an electrical connection or utility cabinet/box',
 'trash_can':'a bin for discarded waste', 'fire_hydrant':'a water outlet used by firefighters',
 'manhole':'a cover for an underground access opening', 'catch_basin':'a storm-water drain inlet or grate',
 'utility_pole':'a pole supporting utility cables, not just any vertical post',
 'store_sign':'a sign identifying a shop or business', 'cctv_camera':'a surveillance camera, not a traffic signal',
 'bench':'a public seating bench', 'mailbox':'a postal collection or delivery box',
 'bike_rack':'a structure for parking or securing bicycles',
 'information_sign':'a sign conveying public information, distinct from shop signs and traffic-control signs'}
VARIANTS={'crop_free':('crop','free'),'context_free':('context','free'),'context_defined':('context','defined')}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def size_bin(box):
 area=box[2]*box[3]
 return 'small' if area<1024 else 'medium' if area<9216 else 'large'
def prompt(variant):
 view,style=VARIANTS[variant]
 text=('Identify the target in the first image (an actual detector crop). '
       +('The second image is context; its red rectangle marks the same target. Do not classify a different nearby object. ' if view=='context' else '')
       +'Use visual evidence only. Do not invent details or unreadable text. '
       +'An unfamiliar object or unreadable image is NOT background. '
       +'decision must be object, background, or uncertain. Use background only for clear non-object/irrelevant texture, '
       +'not for an object absent from a vocabulary. Use uncertain when visibility is insufficient. ')
 if style=='defined':
  text+='Known facility labels and definitions: '+json.dumps(DEFINITIONS)+'. '
  text+='If a visible object is outside these labels, use label other_object and name it in description. If unidentifiable use label unknown. '
 else:text+='Name the object freely in a short English noun phrase. Use unknown if it cannot be identified. '
 return text+'Return JSON only: {"label":"...","decision":"object|background|uncertain","visible_text":"","description":"short visual description"}. Use an empty visible_text if unreadable. No reasoning paragraphs.'
def parse(text):
 # No automatic repair or retries that could hide invalid output.
 try:
  v=json.loads(text)
  if not isinstance(v,dict) or any(not isinstance(v.get(k),str) for k in ['label','decision','visible_text','description']):return None
  if v['decision'] not in ['object','background','uncertain']:return None
  return v
 except (ValueError,TypeError):return None
ALIASES={x:x for x in LABELS}
for key,vals in {
 'street_light':['street lamp','street light','streetlight','street light fixture'],
 'junction_box':['junction box','electrical junction box','electrical cabinet','utility box'],
 'trash_can':['trash can','garbage bin','waste bin','rubbish bin'],
 'fire_hydrant':['fire hydrant','hydrant'],'manhole':['manhole cover','manhole'],
 'catch_basin':['storm drain','catch basin','drain grate','storm drain grate'],
 'utility_pole':['utility pole','electric pole','telephone pole'],
 'store_sign':['store sign','shop sign','business sign'],
 'cctv_camera':['cctv camera','surveillance camera','security camera'],
 'bench':['bench','park bench'],'mailbox':['mailbox','postbox','post box','mail box'],
 'bike_rack':['bike rack','bicycle rack'],'information_sign':['information sign','informational sign']}.items():
 for v in vals:ALIASES[v]=key
def normalize(x):return ALIASES.get(re.sub(r'\s+',' ',x.lower().strip()),None)
