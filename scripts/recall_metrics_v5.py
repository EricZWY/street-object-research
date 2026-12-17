"""One-to-one maximum matching recall at fixed ranked candidate budgets."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from collections import defaultdict
def recall_metrics(gt,pred):
    by=defaultdict(list);truth=defaultdict(list)
    for p in pred:by[p['image_id']].append(p)
    for g in gt['annotations']:truth[g['image_id']].append(g)
    result={}
    for budget in [100,300,1000]:
      for threshold in [.001,.01,.1]:
        for aware in [False,True]:
          counts=np.zeros(13,int);den=np.zeros(13,int);small=[0,0];num=[]
          for im in gt['images']:
            gg=truth[im['id']];pp=sorted([p for p in by[im['id']] if p['score']>=threshold],key=lambda p:-p['score'])[:budget];num.append(len(pp))
            a=np.array([g['bbox'] for g in gg],float).reshape(-1,4);b=np.array([p['bbox'] for p in pp],float).reshape(-1,4);ac=np.array([g['category_id'] for g in gg]);bc=np.array([p['category_id'] for p in pp]);area=a[:,2:].prod(1);ba=b[:,2:].prod(1);a[:,2:]+=a[:,:2];b[:,2:]+=b[:,:2]
            inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2);iou=inter/(area[:,None]+ba[None,:]-inter+1e-9);edge=iou>=.5
            if aware:edge &= ac[:,None]==bc[None,:]
            matched=maximum_bipartite_matching(csr_matrix(edge),perm_type='column')>=0 if len(pp) and len(gg) else np.zeros(len(gg),bool)
            for c in range(13):den[c]+=sum(ac==c);counts[c]+=sum(matched&(ac==c))
            mask=(np.minimum(a[:,2]-a[:,0],a[:,3]-a[:,1])*960/max(im['width'],im['height']))<8;small[0]+=sum(matched&mask);small[1]+=sum(mask)
          per=np.divide(counts,den,out=np.zeros(13,float),where=den>0)
          result[f"{'class' if aware else 'proposal'}_R50_K{budget}_s{threshold}"]={'micro_recall':float(counts.sum()/den.sum()),'macro_recall':float(per.mean()),'seen_macro':float(per[:8].mean()),'novel_macro':float(per[8:].mean()),'matched':int(counts.sum()),'gt':int(den.sum()),'per_class':per.tolist(),'per_class_matched':counts.tolist(),'per_class_gt':den.tolist(),'small_short8_recall':small[0]/small[1] if small[1] else None,'mean_candidates':float(np.mean(num))}
    return result
