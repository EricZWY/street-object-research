import contextlib,io,runpy,json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
with contextlib.redirect_stdout(io.StringIO()):
 d=runpy.run_path(str(Path(__file__).with_name('complement_v5.py')))
gt,pred,truth,edges=[d[k] for k in ['gt','pred','truth','edges']]
out={}
for name,na,nb in [('A1000',1000,0),('B1000',0,1000),('A500+B500',500,500),('A1000+B1000',1000,1000)]:
 counts={k:np.zeros((3,2),int) for k in ['original_area','full960_area','full960_short_side']}
 for im in gt['images']:
  i=im['id'];gg=truth[i];pp=pred[0][i][:na]+pred[1][i][:nb]
  hit=maximum_bipartite_matching(csr_matrix(edges(gg,pp)),perm_type='column')>=0
  scale=960/max(im['width'],im['height'])
  for g,h in zip(gg,hit):
   w,he=g['bbox'][2:];area=w*he
   bins={'original_area':np.searchsorted([32**2,96**2],area,side='right'),'full960_area':np.searchsorted([32**2,96**2],area*scale**2,side='right'),'full960_short_side':np.searchsorted([8,16],min(w,he)*scale,side='right')}
   for k,b in bins.items():counts[k][b]+=[int(h),1]
 out[name]={k:[{'matched':int(a),'gt':int(b),'recall':float(a/b) if b else None} for a,b in v] for k,v in counts.items()}
payload={'results':out,'method':'Class-agnostic IoU .5; match all GT jointly then stratify. Original area and full-image long-edge960 area use thresholds 32^2 and96^2; short-side bins <8,8-16,>=16. Full960 is scale descriptor, not actual tiled model input size. Matching tie assignment may affect strata. Not COCO AR.'}
Path(__file__).with_name('complement_v5_results').joinpath('size_audit.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
print(json.dumps(payload,indent=2))
