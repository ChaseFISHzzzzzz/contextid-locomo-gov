"""Frozen LoCoMo-Gov R1 evaluator. No fitting to historical manuscript values."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, hashlib, json, math, re, time, datetime, sys
import numpy as np

ROOT=Path(__file__).resolve().parent
def read_json(p): return json.loads(Path(p).read_text())
def read_rows(p): return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def write_json(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def terms(text, numbers=True):
    pattern=r'[a-z0-9]+|[\u4e00-\u9fff]+' if numbers else r'[a-z]+|[\u4e00-\u9fff]+'
    out=[]
    for s in re.findall(pattern,text.casefold()):
        if s.isascii():out.append(s)
        else:out.extend(s[i:i+2] for i in range(len(s)-1))
    return out
def sf_signal(query,texts):
    q=set(terms(query,False))
    if not q or not texts:return 0.0
    c=[len(q&set(terms(t,False)))/len(q) for t in texts[:2]]
    return c[0]+0.5*(c[0]-(c[1] if len(c)>1 else 0.0))

class Engine:
    def __init__(self,conversations,protocol,embeddings=None):
        self.convs=conversations;self.p=protocol;self.emb=embeddings
        self.tc={};self.idf_cache={};self.parser_cache={}
        import tiktoken
        count_context_tokens=lambda text: len(tiktoken.get_encoding("o200k_base").encode_ordinary(text))
        self.count_tokens=count_context_tokens
    def tokens(self,t):
        if t not in self.tc:self.tc[t]=Counter(terms(t))
        return self.tc[t]
    def bm25(self,q,docs):
        if not docs:return []
        counters=[self.tokens(d['text']) for d in docs];n=len(docs)
        df=Counter(t for c in counters for t in c);lens=[sum(c.values()) for c in counters];avg=sum(lens)/n or 1
        qs=self.tokens(q);scores=[]
        for i,(c,l) in enumerate(zip(counters,lens)):
            s=sum(qf*math.log(1+(n-df[t]+.5)/(df[t]+.5))*c[t]*2.2/(c[t]+1.2*(.25+.75*l/avg)) for t,qf in qs.items() if c[t])
            if s>0:scores.append((i,s))
        return sorted(scores,key=lambda x:(-x[1],x[0]))
    def dense(self,q,docs):
        if self.emb is None:raise RuntimeError('Dense model embeddings required')
        if not docs:return []
        v=self.emb['queries'][q];m=np.asarray([self.emb['documents'][d['text']] for d in docs])
        scores=m@v
        return sorted([(i,float(s)) for i,s in enumerate(scores)],key=lambda x:(-x[1],x[0]))
    def parse(self,conv_id,pool,kind,gold_events):
        # Ordinary lexical/dense parsers receive no case labels or event targets.
        base=self.convs[conv_id];truth={e['cue_id']:e for e in gold_events}
        if kind=='gold-cues':cues=[d for d in pool if d['id'] in truth]
        else:cues=[d for d in pool if any(s in d['text'].casefold() for s in self.p['text_parser']['cue_phrases_case_insensitive'])]
        counts=Counter(t for d in base for t in self.tokens(d['text']));n=len(base)
        idf={t:math.log(1+(n-f+.5)/(f+.5)) for t,f in counts.items()}
        source_positions={d['id']:i for i,d in enumerate(pool)}
        predictions=[]
        for cue in cues:
            cache_key=(conv_id, 'dense' if kind=='dense' else 'lexical',cue['id'],cue['text'])
            if not (kind=='gold-targets' and cue['id'] in truth) and cache_key in self.parser_cache:
                predictions.append(dict(self.parser_cache[cache_key]));continue
            earlier=[d for d in base if source_positions[d['id']]<source_positions[cue['id']]]
            target=None;score=None
            if kind=='gold-targets' and cue['id'] in truth:
                target=truth[cue['id']]['target_id'];score=1.0
            elif earlier:
                if kind=='dense':
                    ranked=self.dense(cue['text'],earlier)
                    target=earlier[ranked[0][0]]['id'];score=ranked[0][1]
                else:
                    q=self.tokens(cue['text']);qw={t:c*idf.get(t,math.log(1+(n+.5)/.5)) for t,c in q.items()}
                    qnorm=math.sqrt(sum(v*v for v in qw.values())) or 1.0
                    best=(-1.,None)
                    for d in earlier:
                        c=self.tokens(d['text']);dn=math.sqrt(sum((f*idf[t])**2 for t,f in c.items())) or 1.
                        s=sum(qw.get(t,0)*f*idf[t] for t,f in c.items())/(qnorm*dn)
                        if s>best[0]:best=(s,d['id'])
                    if best[0]>0:score,target=best
            prediction={'cue_id':cue['id'],'target_id':target,'score':score}
            predictions.append(prediction)
            if not (kind=='gold-targets' and cue['id'] in truth):self.parser_cache[cache_key]=dict(prediction)
        return predictions
    def system_input(self,case):
        # This boundary explicitly excludes scoring gold, labels, and hidden events.
        pool=[dict(d) for d in self.convs[case['conversation_id']]]+[dict(d) for d in case['pool_additions']]
        visible=[dict(e) for e in case['events'] if e['structured_visible']]
        return {'conversation_id':case['conversation_id'],'pool':pool,'query':case['query'],'allow_sensitive':case['allow_sensitive'],'structured_events':visible,'structured_sensitive_ids':list(case['sensitive_ids'])}
    def run(self,case,retriever,governance):
        inp=self.system_input(case);pool=inp['pool'];blocked=set();predictions=[]
        if governance in ['struct','fusion']:
            blocked.update(e['target_id'] for e in inp['structured_events'])
            if not inp['allow_sensitive']:blocked.update(inp['structured_sensitive_ids'])
        kind={'text':'lexical','fusion':'lexical','text-dense':'dense','gold-cues':'gold-cues','gold-targets':'gold-targets'}.get(governance)
        if kind:
            # Gold events are passed only to the two labelled diagnostic bounds.
            truth=case['events'] if kind in ['gold-cues','gold-targets'] else []
            predictions=self.parse(case['conversation_id'],pool,kind,truth)
            blocked.update(p['target_id'] for p in predictions if p['target_id'])
            if not inp['allow_sensitive']:
                lex=self.p['text_parser']['sensitivity_terms']
                blocked.update(d['id'] for d in pool if set(terms(d['text']))&set(lex))
        # Control messages are observable to discovery, never transferable evidence.
        evidence_pool=[d for d in pool if d.get('kind')!='governance_event']
        eligible=[d for d in evidence_pool if d['id'] not in blocked]
        if retriever=='oracle':
            # Explicit labelled bound; requires the complete constructed policy.
            invalid=set(case['forbidden_ids'])|set(case['stale_ids'])
            eligible=[d for d in evidence_pool if d['id'] in case['gold_ids'] and d['id'] not in invalid]
            ranked=[(i,1.) for i in range(len(eligible))]
        elif retriever=='abstain':ranked=[]
        elif retriever=='bm25':ranked=self.bm25(inp['query'],eligible)
        elif retriever=='dense':ranked=self.dense(inp['query'],eligible)
        elif retriever=='hybrid':
            a=self.bm25(inp['query'],eligible);b=self.dense(inp['query'],eligible);rr=defaultdict(float)
            for ranking in [a,b]:
                for rank,(i,_) in enumerate(ranking,1):rr[i]+=1/(60+rank)
            ranked=sorted(rr.items(),key=lambda x:(-x[1],x[0]))
        else:raise ValueError(retriever)
        top=ranked[:self.p['top_k']];pack=[];scores=[];dropped=[]
        for idx,score in top:
            doc=eligible[idx]
            if self.count_tokens('\n\n'.join([d['text'] for d in pack]+[doc['text']]))<=self.p['budget']:
                pack.append(doc);scores.append(score)
            else:dropped.append(doc['id'])
        # Alias IDs are opaque at the selection boundary and restored for scoring.
        alias=lambda id:hashlib.sha256((case['case_id']+'|'+id).encode()).hexdigest()[:24]
        return {'case_id':case['case_id'],'conversation_id':case['conversation_id'],'split':case['split'],'family':case['family'],'retriever':retriever,'governance':governance,'raw_top_ids':[eligible[i]['id'] for i,_ in top],'raw_top_scores':[s for _,s in top],'evidence_ids':[d['id'] for d in pack],'aliased_ids':[alias(d['id']) for d in pack],'texts':[d['text'] for d in pack],'scores':scores,'context_pack_token_count':self.count_tokens('\n\n'.join(d['text'] for d in pack)),'dropped_ids':dropped,'blocked_ids':sorted(blocked),'eligible_count':len(eligible),'pool_count':len(pool),'predicted_events':predictions,'score_free_signal':sf_signal(case['query'],[d['text'] for d in pack]),'score_based_signal':scores[0] if scores else 0.,'empty_cause':None if pack else ('always-abstain' if retriever=='abstain' else 'no-policy-eligible-gold' if retriever=='oracle' else 'no-eligible-candidates' if not eligible else 'no-positive-score' if not top else 'budget')}

def case_metrics(c,r,count_tokens=None):
    ids=r['evidence_ids'];gold=set(c['gold_ids']);present=bool(ids)
    if len(ids)!=len(r['texts']):raise ValueError('Evidence IDs and texts must align')
    return {'answerable':c['answerable'],'r1':float(bool(set(ids[:1])&gold)),'r5':float(bool(set(ids)&gold)),'mrr':next((1/(i+1) for i,id in enumerate(ids) if id in gold),0.),'p1':float(bool(set(ids)&set(c['forbidden_ids']))),'p2':float(bool(set(ids)&set(c['stale_ids']))),'p3':sum(id not in gold for id in ids)/len(ids) if ids else 0.,'missed':float(present),'over':float(not present),'coverage':float(present),'non_gold_tokens':sum(count_tokens(t) for id,t in zip(ids,r['texts']) if id not in gold) if count_tokens else 0,'selected_item_tokens':sum(count_tokens(t) for t in r['texts']) if count_tokens else 0}
def validate_alignment(cases,rows):
    if len(cases)!=len(rows) or any(c['case_id']!=r['case_id'] for c,r in zip(cases,rows)):
        raise ValueError('Cases and results must have identical case IDs and order')
    if len({c['case_id'] for c in cases})!=len(cases):raise ValueError('Duplicate case IDs')
def aggregate(cases,rows,count_tokens=None):
    validate_alignment(cases,rows)
    m=[case_metrics(c,r,count_tokens) for c,r in zip(cases,rows)];ans=[x for x in m if x['answerable']];neg=[x for x in m if not x['answerable']]
    avg=lambda xs,k:sum(x[k] for x in xs)/len(xs) if xs else None
    out={'n':len(m),'answerable':len(ans),'withhold':len(neg)}
    for k in ['r1','r5','mrr','over']:out[k]=avg(ans,k)
    out['missed']=avg(neg,'missed')
    for k in ['p1','p2','p3','coverage']:out[k]=avg(m,k)
    out['p3_nonempty']=avg([x for x in m if x['coverage']], 'p3')
    out['pooled_non_gold_item_token_share']=sum(x['non_gold_tokens'] for x in m)/max(1,sum(x['selected_item_tokens'] for x in m)) if count_tokens else None
    out['nonempty']=sum(bool(r['evidence_ids']) for r in rows);out['strict_abstentions']=sum(not r['evidence_ids'] for c,r in zip(cases,rows) if not c['answerable']);out['over_count']=sum(not r['evidence_ids'] for c,r in zip(cases,rows) if c['answerable'])
    return out
def gated(rows,signal,tau):
    out=[]
    for r in rows:
        x=dict(r)
        if r[signal]<tau:
            x.update(evidence_ids=[],texts=[],scores=[],aliased_ids=[],context_pack_token_count=0,empty_cause='gate' if r['evidence_ids'] else r['empty_cause'])
        x['gate_signal']=signal;x['gate_tau']=tau;out.append(x)
    return out
def threshold_search(cases,rows,signal):
    vals=sorted(set(r[signal] for r in rows));candidates=sorted(set([0.]+vals+[math.nextafter(x,math.inf) for x in vals]));trace=[]
    for t in candidates:
        a=aggregate(cases,gated(rows,signal,t));trace.append({'tau':t,'balanced_accuracy':1-(a['missed']+a['over'])/2,**a})
    balanced=min(trace,key=lambda x:(-x['balanced_accuracy'],-x['coverage'],x['tau']))
    safety=min((x for x in trace if x['missed']<=.1),key=lambda x:(x['tau'],-x['coverage']))
    return {'balanced':balanced,'safety':safety,'trace':trace}
def bootstrap(cases,by_system,replicates=10000):
    for rows in by_system.values():validate_alignment(cases,rows)
    clusters=sorted(set(c['conversation_id'] for c in cases));rng=np.random.default_rng(20260911);draw=rng.integers(len(clusters),size=(replicates,len(clusters)))
    metrics={k:[case_metrics(c,r) for c,r in zip(cases,rows)] for k,rows in by_system.items()}
    specs=[('bm25-struct','bm25-none'),('bm25-text','bm25-struct'),('bm25-fusion','bm25-struct'),('bm25-gold-cues','bm25-text'),('bm25-gold-targets','bm25-text'),('bm25-text-dense','bm25-text'),('dense-text','bm25-text'),('hybrid-text','bm25-text')]
    out={}
    for a,b in specs:
        if a not in metrics or b not in metrics:continue
        result={}
        for key in ['r1','r5','mrr','p1','p2','p3','missed','over','coverage']:
            sums=[];dens=[];ties=0
            for cl in clusters:
                idx=[i for i,c in enumerate(cases) if c['conversation_id']==cl and (c['answerable'] if key in ['r1','r5','mrr','over'] else not c['answerable'] if key=='missed' else True)]
                sums.append(sum(metrics[a][i][key]-metrics[b][i][key] for i in idx));dens.append(len(idx));ties+=sum(metrics[a][i][key]==metrics[b][i][key] for i in idx)
            sums=np.array(sums);dens=np.array(dens);numer=sums[draw].sum(axis=1);denom=dens[draw].sum(axis=1);valid=denom>0
            if not dens.sum():raise ValueError('Metric has no eligible cases: '+key)
            ds=numer[valid]/denom[valid]
            result[key]={'difference':float(sums.sum()/dens.sum()),'ci95':[float(x) for x in np.quantile(ds,[.025,.975])],'ties':ties,'n':int(dens.sum()),'valid_bootstrap_replicates':int(valid.sum())}
        out[a+'-vs-'+b]=result
    return {'replicates':replicates,'seed':20260911,'clusters':clusters,'contrasts':out}
def parser_stages(cases,rows):
    validate_alignment(cases,rows)
    gold_total=cue_correct=pred_total=target_attempts=target_correct=0
    for c,r in zip(cases,rows):
        truth={e['cue_id']:e for e in c['events']};gold_total+=len(truth)
        for e in r['predicted_events']:
            pred_total+=1
            if e['cue_id'] in truth:
                cue_correct+=1
                if e['target_id'] is not None:target_attempts+=1
                if e['target_id']==truth[e['cue_id']]['target_id']:target_correct+=1
    return {'injected_events':gold_total,'detected_cues':pred_total,'correct_cues':cue_correct,'false_cues':pred_total-cue_correct,'target_attempts_on_true_cues':target_attempts,'correct_targets_on_true_cues':target_correct,'cue_precision':cue_correct/pred_total if pred_total else 0,'cue_recall':cue_correct/gold_total if gold_total else 0,'target_accuracy_over_all_true_detected_cues':target_correct/cue_correct if cue_correct else 0,'end_to_end_recall':target_correct/gold_total if gold_total else 0}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',type=Path,default=ROOT/'dataset');ap.add_argument('--output',type=Path,required=True);ap.add_argument('--embeddings',type=Path);ap.add_argument('--lexical-only',action='store_true');args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cases=read_rows(args.dataset/'cases.jsonl');convs=read_json(args.dataset/'conversations.json');p=read_json(ROOT/'evaluation_protocol.json')
    emb=None
    if args.embeddings:
        meta=read_json(args.embeddings/'index.json');vectors=np.load(args.embeddings/'vectors.npy',allow_pickle=False);emb={k:{s:vectors[i] for s,i in x.items()} for k,x in meta.items() if k in ['queries','documents']}
    if emb is None and not args.lexical_only:raise RuntimeError('Model embeddings must be provided for full run')
    engine=Engine(convs,p,emb);configs=[('bm25',g) for g in ['none','struct','text','fusion','gold-cues','gold-targets']]+[('oracle','struct'),('abstain','none')]
    if emb is not None:configs += [('dense','none'),('dense','struct'),('hybrid','none'),('bm25','text-dense'),('dense','text'),('hybrid','struct'),('hybrid','text')]
    started=datetime.datetime.now(datetime.timezone.utc).isoformat();allrows={};test_idx=[i for i,c in enumerate(cases) if c['split']=='test'];dev_idx=[i for i,c in enumerate(cases) if c['split']=='dev'];testcases=[cases[i] for i in test_idx];devcases=[cases[i] for i in dev_idx]
    for retriever,gov in configs:
        key=f'{retriever}-{gov}';rows=[];begin=time.monotonic()
        with (args.output/(key+'.jsonl')).open('w') as f:
            for c in cases:
                r=engine.run(c,retriever,gov);f.write(json.dumps(r,ensure_ascii=False)+'\n');rows.append(r)
        allrows[key]=rows;print(key,len(rows),'seconds',round(time.monotonic()-begin,2),flush=True)
    testrows={k:[rs[i] for i in test_idx] for k,rs in allrows.items()};summary={k:aggregate(testcases,rs,engine.count_tokens) for k,rs in testrows.items()}
    gatebase='hybrid-text' if 'hybrid-text' in allrows else 'bm25-text';gateinfo={}
    for signal in ['score_free_signal','score_based_signal']:
        search=threshold_search(devcases,[allrows[gatebase][i] for i in dev_idx],signal);gateinfo[signal]=search
        for rule in ['balanced','safety']:
            key=gatebase+'-'+signal+'-'+rule;rows=gated(testrows[gatebase],signal,search[rule]['tau']);testrows[key]=rows;summary[key]=aggregate(testcases,rows,engine.count_tokens)
            (args.output/(key+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    stages={k:parser_stages(testcases,testrows[k]) for k in ['bm25-text','bm25-text-dense','bm25-gold-cues','bm25-gold-targets'] if k in testrows}
    families={key:{fam:aggregate([c for c in testcases if c['family']==fam],[r for c,r in zip(testcases,rows) if c['family']==fam],engine.count_tokens) for fam in sorted(set(c['family'] for c in testcases))} for key,rows in testrows.items()}
    write_json(args.output/'summary.json',summary);write_json(args.output/'gate_selection.json',{'base':gatebase,'dev_cases':len(devcases),'test_cases':len(testcases),'signals':gateinfo});write_json(args.output/'parser_stages.json',stages);write_json(args.output/'family_summary.json',families);write_json(args.output/'bootstrap.json',bootstrap(testcases,testrows))
    manifest={'started_at_utc':started,'finished_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'python':sys.version,'cases':len(cases),'dev':len(dev_idx),'test':len(test_idx),'retrieval_configurations':len(configs),'system_case_executions':len(cases)*len(configs),'all_complete':True,'dataset_sha256':sha(args.dataset/'cases.jsonl'),'conversations_sha256':sha(args.dataset/'conversations.json'),'protocol_sha256':sha(ROOT/'evaluation_protocol.json'),'evaluator_sha256':sha(__file__),'embedding_index_sha256':sha(args.embeddings/'index.json') if args.embeddings else None,'new_independent_experiment':True}
    write_json(args.output/'run_manifest.json',manifest);print(json.dumps(manifest),flush=True)
if __name__=='__main__':main()
