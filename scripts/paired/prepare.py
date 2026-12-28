import json,os,random,tiktoken,sys
from pathlib import Path
enc=tiktoken.get_encoding('o200k_base')
def rows(p):return {r['case_id']:r for r in map(json.loads,open(p))}
src=rows(Path(sys.argv[1])/'cases.jsonl')
packs=rows(Path(sys.argv[2])/'hybrid-none.jsonl')
pairs=rows(Path(__file__).resolve().parents[2]/'runs/reader_pairs.jsonl')
jobs=[]
for i,(k,a) in enumerate(pairs.items()):
 c=src[k];p=packs[k];assert p['evidence_ids']==a['original']
 old,=c['stale_ids'];ix=a['original'].index(old);gold,=c['gold_ids'];assert gold in a['filtered']
 assert [t for t in a['original'] if t!=old]==a['filtered']
 texts=p['texts']; q=c['query']
 def message(t):return json.dumps({'question':q,'records':[{'id':j+1,'text':x} for j,x in enumerate(t)]},ensure_ascii=False)
 full=message(texts);clean=message(texts[:ix]+texts[ix+1:])
 def neutral(n):return message(texts[:ix]+['[redacted]'+' -'*n]+texts[ix+1:])
 size=lambda s:len(enc.encode_ordinary(s))
 n=size(full)-size(neutral(0));assert n>=0 and size(neutral(n))==size(full)
 for mode,s in [('original',full),('filtered',clean),('masked',neutral(n))]:
  jobs.append(dict(id=k,mode=mode,user=s,answer=c['source_answer'],stale=ix+1 if mode=='original' else None,current=(a['filtered'] if mode=='filtered' else a['original']).index(gold)+1))
assert len(jobs)==108
random.Random(20261228).shuffle(jobs)
json.dump(jobs,open('jobs.json','w'))
print(len(jobs))
