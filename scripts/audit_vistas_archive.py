import argparse,zipfile,json,io,time
from pathlib import Path
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);w=p.parse_args().workspace;o=w/'reports/vistas_audit';o.mkdir(parents=True,exist_ok=True)
zp=w/'data/Vistas/mapillary-vistas-dataset_public_v2.0.zip';res={'archive_bytes':zp.stat().st_size,'splits':{},'sample_decode':[]}
with zipfile.ZipFile(zp) as z:
 names={i.filename for i in z.infolist() if not i.is_dir()};c=json.loads(z.read('config_v2.0.json'));res['version']=c['version'];res['label_entries']=len(c['labels']);res['evaluated_labels']=sum(x['evaluate'] for x in c['labels']);res['uncompressed_bytes']=sum(i.file_size for i in z.infolist())
 (o/'config_v2.0.json').write_text(json.dumps(c,indent=2),encoding='utf8')
 for split in ['training','validation','testing']:
  imgs={Path(n).stem for n in names if n.startswith(split+'/images/')};r={'images':len(imgs)}
  if split!='testing':
   for kind,ext in [('labels','.png'),('instances','.png'),('polygons','.json'),('panoptic','.png')]:
    ids={Path(n).stem for n in names if n.startswith(split+'/v2.0/'+kind+'/') and n.endswith(ext)};r[kind]={'count':len(ids),'missing':len(imgs-ids),'extra':len(ids-imgs)}
   for key in sorted(imgs)[:3]:
    sizes={}
    for kind in ['images','v2.0/labels','v2.0/instances']:
     ext='.jpg' if kind=='images' else '.png'
     with Image.open(io.BytesIO(z.read(f'{split}/{kind}/{key}{ext}'))) as im:im.load();sizes[kind]={'size':list(im.size),'mode':im.mode}
    assert len({tuple(v['size']) for v in sizes.values()})==1
    res['sample_decode'].append({'split':split,'key':key,'files':sizes})
  res['splits'][split]=r
 print(json.dumps(res),flush=True)
 checked=0;start=time.time()
 for info in z.infolist():
  if info.is_dir():continue
  with z.open(info) as f:
   while f.read(4*1024*1024):pass
  checked+=1
  if checked%20000==0:print('CRC checked',checked,flush=True)
 res['crc_checked_files']=checked;res['crc_all_passed']=True;res['crc_seconds']=time.time()-start
(o/'summary.json').write_text(json.dumps(res,indent=2),encoding='utf8');print('COMPLETE',json.dumps(res),flush=True)
