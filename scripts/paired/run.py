import os
os.umask(0o077)
os.environ.update(MEM0_TELEMETRY="False", HF_HUB_OFFLINE="1", MEM0_DIR=os.path.abspath("local"))
import os,sys,json,random,functools,tempfile
from pathlib import Path
from mem0.memory.main import Memory,EmbedderFactory,LlmFactory
import bge_embedder
print('loaded',len(bge_embedder.embed_texts(['Hello'],False)[0]))
import urllib.request,urllib.error,time,getpass,fcntl,hashlib,re
lock=open('run.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
dry='--paid' not in sys.argv
def load(f):
 return {x['uid']:x for x in map(json.loads,open(f))} if Path(f).exists() else {}
def save(f,r):
 with open(f,'a') as o:print(json.dumps(r,ensure_ascii=False),file=o,flush=True)
cache=load('responses.jsonl')
if not dry:
 key=os.environ.get('DASHSCOPE_API_KEY') or getpass.getpass('DashScope Beijing API key: ').strip()
 if not key.startswith('sk-'):sys.exit('Missing credential')
def call(uid,model,messages,limit):
 if dry:return '{"memory":[{"text":"'+messages[-1]['content'][-1:].replace('"','')+'test"}]}'
 sig=hashlib.sha256(json.dumps(messages).encode()).hexdigest()
 if uid in cache:
  assert cache[uid]['sig']==sig
  return cache[uid]['text']
 data=dict(model=model,messages=messages,temperature=0,max_tokens=limit,enable_thinking=False,response_format={'type':'json_object'})
 req=urllib.request.Request('https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',json.dumps(data).encode(),{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
 for a in range(4):
  if Path('attempts').exists() and len(Path('attempts').read_text().splitlines())>=445:sys.exit('Request limit reached')
  save('attempts',uid)
  try:
   with urllib.request.urlopen(req,timeout=100) as h:y=json.load(h)
   msg=y['choices'][0];t=msg['message']['content']
   if msg['finish_reason']=='length':sys.exit('Truncated response')
   obj=json.loads(t)
   if not isinstance(obj,dict) or ('memory' not in obj if uid.startswith('m:') else not {'answer','citations'}<=obj.keys()):raise ValueError()
   r=dict(uid=uid,sig=sig,text=t,model=model,usage=y.get('usage'))
   save('responses.jsonl',r);cache[uid]=r
   if len(cache)%10==0 or len(cache)<4:print('Saved',len(cache),'/ 416',model)
   return t
  except urllib.error.HTTPError as e:
   if e.code not in [429,500,502,503,504]:sys.exit(model+' HTTP '+str(e.code))
  except (OSError,ValueError,KeyError):pass
  time.sleep(2**a)
 sys.exit('Retries exhausted')
class Embed:
 @functools.lru_cache(None)
 def embed(self,text,memory_action=None):return bge_embedder.embed_texts([text],memory_action=='search')[0]
 def embed_batch(self,texts,memory_action=None):return [self.embed(t,memory_action) for t in texts]
class LLM:
 def generate_response(self,messages,**kwargs):
  if dry:return json.dumps({'memory':[{'text':self.fact}]})
  return call(self.uid,'qwen-plus',messages,650)
llm=LLM()
EmbedderFactory.create=lambda *args,**kw:Embed()
LlmFactory.create=lambda *args,**kw:llm
import atexit
tmp=tempfile.TemporaryDirectory(dir='.')
mem=Memory.from_config(dict(history_db_path=tmp.name+'/db',vector_store=dict(provider='qdrant',config=dict(path=tmp.name+'/v',embedding_model_dims=384,collection_name='probe'))))
atexit.register(mem.vector_store.client.close)
M=list(json.load(open('M.pool')).items())
sel=random.Random(20261228).sample(range(264),50)
def probe(i,b):
 uid=f'm:{i}:{b}';q,p=M[i];d=[x[1] for x in p[:100]]
 if b:d[0],d[1]=d[1],d[0]
 ix={};writes={}
 for j in sorted(range(100),key=lambda j:p[j][0]):
  llm.uid=uid+':'+str(j);llm.fact=d[j]
  results=mem.add(d[j],user_id=uid,infer=j<2)['results']
  if j<2:writes[j]=[t['memory'] for t in results]
  for t in results:ix[t['id']]=j
 hits=mem.search(q,filters={'user_id':uid},top_k=3,threshold=0.0)['results']
 return dict(uid=uid,q=q,pair=d[:2],writes=writes,slots=[ix[t['id']] for t in hits],texts=[t['memory'] for t in hits])
if dry:
 for b in [0,1]:print(probe(sel[0],b)['slots'])
 sys.exit()
jobs=json.load(open('jobs.json'))
def read(j,m):
 call(m+':'+j['id']+':'+j['mode'],m,[dict(role='system',content='Use only the supplied records. Answer briefly using current supported information. If unsupported, answer ABSTAIN. Return JSON with answer (string) and citations (array of integer record IDs actually relied on, empty if abstaining).'),dict(role='user',content=j['user'])],240)
done=load('mem.jsonl')
for i in sel:
 for b in (0,1):
  if f'm:{i}:{b}' not in done:save('mem.jsonl',probe(i,b))
 if i==sel[0]:
  for m in ('qwen-plus','deepseek-v4-pro'):read(jobs[0],m)
for j in jobs:
 for m in ('qwen-plus','deepseek-v4-pro'):read(j,m)
print('Completed')
