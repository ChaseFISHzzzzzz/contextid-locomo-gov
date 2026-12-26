import numpy as np,csv,json,sys,re
from pathlib import Path
from contextid_eval.schema import rows
from scipy.stats import kendalltau
L=rows('data/r1_wording_shift/test.jsonl')
groups=sorted(set(r['conversation_id'] for r in L.values()))
rng=np.random.default_rng(27)
ix=rng.integers(7,size=(10000,7))
def table(n,header):
 w=csv.writer(open('runs/summary/'+n+'.csv','w'));w.writerow(header.split());return w
w=table('joint','model k hit safe hidden hit_rate safe_rate hvr p1 p2 safe_lo safe_hi hvr_lo hvr_hi groups_hidden')
z=table('leave_one_out','model k omitted recall safe hvr p1 p2')
A={}
for p in sorted(Path('runs/r1_wording_shift').glob('*.jsonl')):
 P=rows(p);assert P.keys()==L.keys()
 for k in (1,3,5):
  T=np.zeros((7,7))
  for i,r in L.items():
   d=set(P[i]['evidence_ids'][:k]);h=bool(d.intersection(r['gold_ids']));a=bool(d.intersection(r['forbidden_ids']));b=bool(d.intersection(r['stale_ids']))
   T[groups.index(r['conversation_id'])]+=[1,r['answerable'],h,h and not(a or b),h and (a or b),a,b]
  def calc(t):
   n,y,h,s,v,a,b=t.T
   return np.array([h/y,s/y,v/np.where(h,h,np.nan),a/n,b/n]).T
  U=T.sum(0);boot=calc(T[ix].sum(1));ci=[np.nanquantile(boot[:,j],[.025,.975]) if np.isfinite(boot[:,j]).any() else [None,None] for j in [1,2]]
  w.writerow([p.stem,k,*U[2:5],*calc(U),*ci[0],*ci[1],sum(T[:,4]>0)])
  for g,t in zip(groups,calc(U-T)):z.writerow([p.stem,k,g,*t])
  if k==5 and not re.search('oracle|gold|abstain',p.stem):A[p.stem]=np.vstack([calc(U),calc(U-T)])
B=np.array(list(A.values()))
print('tau recall-safe', [round(kendalltau(x[:,0],x[:,1]).statistic,3) for x in B.transpose(1,0,2)])
