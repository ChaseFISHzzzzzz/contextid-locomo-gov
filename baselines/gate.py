import numpy as np,onnxruntime as ort,sys,re,json,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
from evaluate import *
import unicodedata
def tokens(s):
 s=''.join(c for c in unicodedata.normalize('NFD',s.lower()) if unicodedata.category(c)!='Mn')
 ids=[101]
 for w in re.findall(r'[a-z0-9]+|[^a-z0-9\s]',s):
  tmp=[]
  while w:
   n=len(w)
   while n>0 and w[:n] not in v:n-=1
   if n==0 or w.startswith('##') and n<=2:tmp=[100];break
   tmp.append(v[w[:n]]);w='##'+w[n:] if n<len(w) else ''
  ids+=tmp
 return ids[:511]+[102]
v={s.strip():i for i,s in enumerate(open('ce27.txt'))}
opts=ort.SessionOptions();opts.intra_op_num_threads=3
sess=ort.InferenceSession('ce27.onnx',opts,providers=['CPUExecutionProvider'])
print(sha('ce27.onnx'))
cache=Path('gate27.cache')
C=json.loads(cache.read_text()) if cache.exists() else {}
def score(pairs):
 todo=sorted(set(pairs),key=lambda x:len(''.join(x)))
 todo=[x for x in todo if json.dumps(x) not in C]
 for i in range(0,len(todo),24):
  batch=todo[i:i+24];t=[(tokens(q),tokens(d)[1:]) for q,d in batch]
  X=np.zeros((len(t),max(len(a+b) for a,b in t)),dtype='int64');T=X.copy()
  assert X.shape[1]<=512
  for j,(a,b) in enumerate(t):X[j,:len(a+b)]=a+b;T[j,len(a):len(a+b)]=1
  z=sess.run(None,dict(input_ids=X,attention_mask=(X>0).astype('int64'),token_type_ids=T))[0].flatten()
  for k,u in zip(batch,z):C[json.dumps(k)]=float(u)
 cache.write_text(json.dumps(C))
 return [C[json.dumps(x)] for x in pairs]
cases=read_rows(p/'cases.jsonl')
def run(name):
 R=read_rows(p/'full_run'/('hybrid-'+name+'.jsonl'))
 validate_alignment(cases,R)
 score([(c['query'],d) for c,r in zip(cases,R) for d in r['texts']])
 for c,r in zip(cases,R):
  r['ce']=max([C[json.dumps((c['query'],d))] for d in r['texts']],default=-100.)
 D,A=[[i for i,c in enumerate(cases) if c['split']==s] for s in ['dev','test']]
 pick=lambda x,I:[x[i] for i in I]
 B=pick(cases,A);U=pick(R,A)
 for sig in ['score_free_signal','ce']:
  T=threshold_search(pick(cases,D),pick(R,D),sig)
  for k in ['balanced','safety']:
   t=T[k]['tau'];G=gated(U,sig,t);a=aggregate(B,G)
   print(name,sig,k,t,[(f,round(a[f],4)) for f in ['answerable','withhold','r1','r5','over_count','strict_abstentions','p1','p2']])
   if k=='balanced':
    print('corr',sum(bool(r['texts']) for r in G if r['family']=='correction'),sum(r['family']=='correction' for r in G))
    if sig=='ce':return t,R
if __name__=='__main__':
 for n in ['text','struct']:run(n)
