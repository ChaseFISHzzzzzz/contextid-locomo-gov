import json,re,math,csv,collections,sys
from collections import Counter
def tok(x):return re.findall(r'[^\W_]+',x.lower())
def bm(ds):
 f=[Counter(tok(x)) for x in ds];n=len(f);avg=sum(sum(x.values()) for x in f)/n
 df=Counter(w for x in f for w in x);post=collections.defaultdict(list)
 for i,x in enumerate(f):
  k=1.2*(.25+.75*sum(x.values())/avg)
  for w,v in x.items():post[w].append((i,math.log(1+(n-df[w]+.5)/(df[w]+.5))*v*2.2/(v+k)))
 def rank(q):
  s=Counter()
  for w in tok(q):
   for i,v in post[w]:s[i]+=v
  return sorted(s,key=lambda i:(-s[i],i))
 return rank
import random
for split in ('control','unseen'):
    tasks=list(map(json.loads,open(f'data/hard/{split}.jsonl')))
    methods={m:[r['ranking'] for r in map(json.loads,open(f'runs/hard/{split}-{m}.jsonl'))] for m in ('bge','e5','cid','mem')}
    methods['bm']=[]
    for t in tasks:
        d=t['d']
        idx=random.Random(27+t['id']//2).sample(range(len(d)),len(d))
        methods['bm'].append([idx[j] for j in bm([d[i] for i in idx])(t['q'])])
    methods['rrf']=[sorted(b,key=lambda j:-(1/(61+b.index(j))+1/(61+e.index(j)))) for b,e in zip(methods['bm'],methods['bge'])]
    for m,v in methods.items():
        ok=[bool(a) and a[0] in t['g'] if t['g'] else not a for a,t in zip(v,tasks,strict=True) if not t['dev']]
        print(split,m,sum(ok[::2]),sum(ok[1::2]),sum(x and y for x,y in zip(ok[::2],ok[1::2])))
