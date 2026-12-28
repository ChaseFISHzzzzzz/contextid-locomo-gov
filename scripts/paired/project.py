"""Project private logs into text-free evaluation records."""
import json,re,sys,hashlib
from pathlib import Path
def digest(s):
    return hashlib.sha256(' '.join(re.findall(r'\w+',s.casefold())).encode()).hexdigest()
def project(path,target):
    path,target=Path(path),Path(target)
    jobs=json.loads((path/'jobs.json').read_text())
    data={r['uid']:r for r in map(json.loads,(path/'responses.jsonl').open())}
    target.mkdir(exist_ok=False)
    with (target/'readers.jsonl').open('w') as out:
        for model in ['qwen-plus','deepseek-v4-pro']:
            for j in jobs:
                t=json.loads(data[model+':'+j['id']+':'+j['mode']]['text'])
                print(json.dumps(dict(model=model,case_id=j['id'],condition=j['mode'],citations=t['citations'],
                    answer_digest=digest(t['answer']),reference_digest=digest(j['answer']),abstained=t['answer']=='ABSTAIN')),file=out)
    with (target/'writes.jsonl').open('w') as out:
        for r in map(json.loads,(path/'mem.jsonl').open()):
            _,i,b=r['uid'].split(':')
            print(json.dumps(dict(index=int(i),direction=int(b),slots=r['slots'],
                writes=[len(r['writes'][str(k)]) for k in [0,1]],
                contradiction_word=any('contradict' in t.lower() for t in r['writes']['1']))),file=out)
if __name__=='__main__':project(*sys.argv[1:])
