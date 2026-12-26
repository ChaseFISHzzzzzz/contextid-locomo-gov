"""Recompute test tables from archived per-case rankings, on CPU."""
import csv, json, random
from pathlib import Path
from contextid_eval.schema import rows
from contextid_eval.audit import audit,project,LEVELS
from contextid_eval.metrics import compute,conversation_scores

def table(name,records):
    with open('runs/summary/'+name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

labels=rows('data/r1_wording_shift/test.jsonl')
metrics='R@1 R@5 SafeHit@5 HVR@5 P1 P2 P4'.split()
assert len(labels)==366 and sum(r['answerable'] for r in labels.values())==148
out=[]
for path in sorted(Path('runs/r1_wording_shift').glob('*.jsonl')):
    pred=rows(path)
    out.append(dict(model=path.stem,**compute(labels,pred,metrics)))
table('r1_test',out)
pred=rows('runs/r1_wording_shift/hybrid-none.jsonl')
detail,macro=conversation_scores(labels,pred,metrics)
assert len(detail)==7
print('Hybrid macro',macro)
visible=rows('data/r1_wording_shift/visible.jsonl')
bad=[];hidden=[]
for key,r in labels.items():
    pack=pred[key]['evidence_ids'][:5]
    if set(pack).intersection(r['forbidden_ids']+r['stale_ids']):
        bad.append(key)
        if set(pack).intersection(r['gold_ids']):
            hidden.append(dict(case_id=key,original=pack,filtered=[x for x in pack if x not in visible[key]['visible_blocked']]))
assert len(bad)==115 and len(hidden)==36
for group in [bad,random.Random(27).sample(sorted(bad),50)]:
    print('Visible flags',sum(bool(set(pred[i]['evidence_ids'][:5]).intersection(visible[i]['visible_blocked'])) for i in group),'/',len(group))
Path('runs/reader_pairs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in hidden))
out=[]
for path in sorted(Path('runs/conflicts').glob('[ML]*-*.jsonl')):
    ds,m=path.stem.split('-')
    gold=rows(f'data/bidirectional_conflicts/{ds}.jsonl')
    assert len(gold)==(264 if ds.startswith('M') else 49)
    out.append(dict(pool=ds,method=m,n=len(gold),**compute(gold,rows(path),['Recall@3','BiPref@3'])))
assert len(out)==42
table('conflicts',out)
gold=rows('data/templates/test.jsonl')
out=[]
for path in sorted(Path('runs/templates').glob('*.jsonl')):
    ps=rows(path)
    subset={i:gold[i] for i in ps}
    s=compute(subset,ps,['R@1','P1'])
    stale=sum('gov.correction.' in i and gold[i]['operations'][0]['record']['text'] in r['texts'] for i,r in ps.items())
    out.append(dict(model=path.stem,n=len(ps),**s,P2=stale/len(ps)))
table('templates',out)
print(out)
traces=rows('data/audit_cases/traces.jsonl','audit_id')
truth=rows('data/audit_cases/truth.jsonl','audit_id')
assert traces.keys()==truth.keys() and len(traces)==100
out=[]
for level in LEVELS:
    codes={i:{a['code'] for a in audit(project(t,level))} for i,t in traces.items()}
    out.append(dict(level=level,expected_code_found=sum(truth[i]['expected_code'] in c for i,c in codes.items()),normal_flagged=sum(bool(c) and not truth[i]['is_fault'] for i,c in codes.items())))
table('audit',out)
print(out)
