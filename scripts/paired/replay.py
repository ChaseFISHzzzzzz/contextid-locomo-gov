"""Run at repository root. No external dependencies."""
from pathlib import Path
import json,random,math,sys
def read(path):
    return list(map(json.loads,Path(path).read_text().splitlines()))
def test(a,b):
    w=sum(x>y for x,y in zip(a,b))
    l=sum(x<y for x,y in zip(a,b))
    return min(1,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
def score(root):
    root=Path(root)
    pairs={x['case_id']:x for x in read('runs/reader_pairs.jsonl')}
    labels={x['case_id']:x for x in read('data/r1_wording_shift/test.jsonl')}
    assert len(pairs)==36
    results={}
    records=read(root/'readers.jsonl')
    assert len(records)==216
    for m in ['qwen-plus','deepseek-v4-pro']:
        out=results[m]={}
        acc={}
        for mode in ['original','filtered','masked']:
            subset={x['case_id']:x for x in records if x['model']==m and x['condition']==mode}
            assert subset.keys()==pairs.keys()
            counts=[]
            for i in sorted(pairs):
                x=subset[i]
                order=pairs[i]['filtered' if mode=='filtered' else 'original']
                assert all(type(j)==int and 1<=j<=len(order) for j in x['citations'])
                cited={order[j-1] for j in x['citations']}
                current=bool(cited.intersection(labels[i]['gold_ids']))
                stale=mode=='original' and bool(cited.intersection(labels[i]['stale_ids']))
                hit=x['answer_digest']==x['reference_digest']
                counts.append((hit,current,stale,hit and stale,stale and not current,x['abstained']))
            acc[mode]=[v[0] for v in counts]
            out[mode]=dict(zip('exact current stale exact_with_stale stale_without_current abstain'.split(),map(sum,zip(*counts))))
            if mode!='original':out[mode]['p_vs_original']=test(acc['original'],acc[mode])
    ids=random.Random(20261228).sample(range(264),50)
    runs=read(root/'writes.jsonl')
    d={(x['index'],x['direction']):x for x in runs}
    assert len(runs)==100 and set(d)=={(i,b) for i in ids for b in (0,1)}
    base={int(x['case_id'].split('-')[-1]):[list(map(int,x[k][:3])) for k in ['forward','reverse']] for x in read('runs/conflicts/M100-mem.jsonl')}
    def metrics(pair):
        return 1 in pair[0],all(1 in v and (0 not in v or v.index(1)<v.index(0)) for v in pair)
    control=[metrics(base[i]) for i in ids]
    mixed=[metrics([d[i,b]['slots'] for b in (0,1)]) for i in ids]
    complete=[v for i,v in zip(ids,mixed) if all(all(d[i,b]['writes']) for b in (0,1))]
    results['mem0']={k:dict(offline=sum(a),mixed=sum(b),p=test(a,b)) for k,a,b in zip(['forward_source_hit','bidirectional_source_win'],zip(*control),zip(*mixed))}
    results['mem0'].update(complete_pairs=len(complete),complete_wins=sum(v[1] for v in complete),no_second=sum(not x['writes'][1] for x in runs),contradict=sum(x['contradiction_word'] for x in runs))
    return results
if __name__=='__main__':print(json.dumps(score(sys.argv[1] if len(sys.argv)>1 else 'runs/paired'),indent=2))
