from contextid_eval.schema import rows
from pathlib import Path
import sys,csv,numpy as np
C=rows("data/r1_wording_shift/visible.jsonl")
L=rows('data/r1_wording_shift/test.jsonl')
g=sorted({r['conversation_id'] for r in L.values()})
ix=np.random.default_rng(27).integers(7,size=(10000,7))
w=csv.writer(open('runs/summary/repair.csv','w'))
w.writerow('model violations flagged matched residual hidden_before hidden_after hit_lost safe_gain_pp safe_delta_k5_k1_pp ci_low ci_high'.split())
for p in sorted(Path('runs/r1_wording_shift').glob('*.jsonl')):
 P=rows(p);T=np.zeros((7,10))
 for i,r in L.items():
  c=C[i];D=P[i]['evidence_ids']
  blocked=set(c["visible_blocked"])
  after=[x for x in D if x not in blocked]
  F=set(r['stale_ids']+r['forbidden_ids']);G=set(r['gold_ids'])
  v=bool(F.intersection(D));a=bool(F.intersection(after));h=bool(G.intersection(D));b=bool(G.intersection(after));alert=D!=after
  T[g.index(r['conversation_id'])]+=[v,alert,v and alert,a,h and v,b and a,h and not b,int(b and not a)-int(h and not v),int(h and not v)-int(bool(G.intersection(D[:1]))),bool(G)]
 def ratio(t):return t[...,8]/t[...,9]*100
 u=T.sum(0);w.writerow([p.stem,*u[:7],u[7]/u[9]*100,ratio(u),*np.quantile(ratio(T[ix].sum(1)),[.025,.975])])
