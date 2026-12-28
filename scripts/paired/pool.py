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

import pyarrow.parquet as pq
rules="""Which sport is X associated with|X is associated with the sport of
What is X famous for|X is famous for
Which country was X created in|X was created in the country of
Which university was X educated at|The univeristy where X was educated is
Who performed X|X was performed by
What position does X play|X plays the position of
Which continent is X located in|X is located in the continent of
Which religion is X affiliated with|X is affiliated with the religion of
Who founded X|X was founded by
Which city did X die in|X died in the city of
Which city did X work in|X worked in the city of
Which city was X born in|X was born in the city of
What type of music does X play|The type of music that X plays is
Where was X founded|X was founded in the city of
What language does X speak|X speaks the language of
What kind of work does X do|X works in the field of
Which company is X produced by|The company that produced X is
Who was X created by|X was created by
Which language was X written in|X was written in the language of
Who is X married to|X is married to
Who is X's child|X's child is
What is the country of citizenship of X|X is a citizen of
Who is the developer of X|X was developed by
Which city is the headquarter of X located in|The headquarters of X is located in the city of
Who is the employer of X|X is employed by
Who is the original broadcaster of X|The origianl broadcaster of X is
What is the X|The X is
Who is the X|The X is"""
def prefix(q):
 for line in rules.splitlines():
  a,b=line.split('|');m=re.fullmatch(a.replace('X','(.+)'),q[:-1])
  if m:return b.replace('X',m[1])+' '
 return '?'
import random,hashlib
assert hashlib.sha256(open("fact.pq","rb").read()).hexdigest()=="24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45"
out={}
for x in pq.read_table('fact.pq').to_pylist():
 if '_sh_' not in x['metadata']['source']:continue
 D=re.findall(r'^\d+\. (.*)$',x['context'],re.M);rank=bm(D)
 for q,A in zip(x['questions'],x['answers']):
  p=prefix(q);I=[i for i,t in enumerate(D) if t.startswith(p)]
  if len(set(D[i] for i in I))<2 or D[I[-1]]!=p+A[0]+'.' or q in out:continue
  old=next(i for i in I[::-1] if D[i]!=D[I[-1]])
  r=list(dict.fromkeys(rank(q)+list(range(len(D)))));random.Random(q).shuffle(r)
  k=list(dict.fromkeys(rank(q)+r));N={}; 
  for j in k:
   if j not in I:N.setdefault(D[j],j)
  out[q]=[(i,D[i]) for i in [old,I[-1]]+list(N.values())[:98]]
assert len(out)==264
json.dump(out,open('M.pool','w'))
