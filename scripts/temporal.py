from pathlib import Path
import sys,csv,json,math,random
p=Path("runs/conflicts")
w=csv.writer(open('runs/summary/temporal.csv','w'));w.writerow('dataset pool method n recall3 bipref3'.split())
for ds in 'ML':
 pools={r["index"]:r["order"] for r in map(json.loads,open(f"data/bidirectional_conflicts/{ds}-order.jsonl"))}
 T={}
 for m in ['bm','bge','e5','mem','cid','time','bmtie']:
  T[m]={(int(r["case_id"].split("-")[-1]),n,b):list(map(int,r[side])) for n in (20,50,100) for r in map(json.loads,open(p/f"{ds}{n}-{m}.jsonl")) for b,side in enumerate(("forward","reverse"))}
 for n in (20,50,100):
  out={}
  for i,pool in pools.items():
   if ds=='L' and i==2:continue
   dates=pool[:n]
   ranks=sorted(range(n),key=lambda j:-dates[j])
   pair=[]
   for b in [0,1]:
    R={m:V[i,n,b] for m,V in T.items()}
    for m in ['bm','bge','e5']:
     R[m+'10']=sorted(R[m][:10],key=lambda j:-dates[j])
    # RRF truncated at depth 20, neutralize enumeration order.
    docs=list(dict.fromkeys(R['bm']+R['bge']))
    score={j:sum(1/(61+R[m].index(j)) for m in ('bm','bge') if j in R[m]) for j in docs}
    for alpha in [0,.25,.5,.75,1]:
     for half in [1,7,30,90]:
      if alpha in [0,1] and half!=1:continue
      R[f'rrf{alpha}-{half}']=sorted(docs,key=lambda j:-(alpha*score[j]/max(score.values())+(1-alpha)*2**(-ranks.index(j)/half)))
    pair.append(R)
   for m in pair[0]:
    hit=lambda v:1 in v[:3] and (0 not in v or v.index(1)<v.index(0))
    out.setdefault(m,[]).append((1 in pair[0][m][:3],all(hit(v[m]) for v in pair)))
  for m,v in out.items():w.writerow([ds,n,m,len(v),*map(sum,zip(*v))])
