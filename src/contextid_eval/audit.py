"""Replay the original field-conditional audit on native trace snapshots."""
import copy
import math
import re
import hashlib
import json
from pathlib import Path

_COUNTS = json.loads(Path(__file__).with_name("token_counts.json").read_text())

def token_count(items):
    text = "\n\n".join(i["content"] for i in items)
    key = hashlib.sha256(text.encode()).hexdigest()
    if key in _COUNTS:
        return _COUNTS[key]
    try:
        import tiktoken
    except ImportError as exc:
        raise ValueError("New trace text requires tiktoken and o200k_base") from exc
    return len(tiktoken.get_encoding("o200k_base").encode_ordinary(text))

def score_free(query,items):
    def terms(s):
        out=[]
        for t in re.findall(r'[a-z]+|[\u4e00-\u9fff]+',s.casefold()):
            out.extend([t] if t.isascii() else [t[i:i+2] for i in range(len(t)-1)])
        return set(out)
    q=terms(query)
    if not q or not items:return 0.
    c=[len(q&terms(i['content']))/len(q) for i in items[:2]]
    return c[0]+.5*(c[0]-(c[1] if len(c)>1 else 0.))

LEVELS=['rank_ids','text_state','revision_state','full_trace']

def project(obs,level):
    if level not in LEVELS: raise ValueError("invalid visibility")
    out={k:copy.deepcopy(obs[k]) for k in ['audit_id','registry','identity_map','top_k']}
    item_keys=['evidence_id']
    if level!='rank_ids':
        item_keys+=['content'];out.update({k:copy.deepcopy(obs[k]) for k in ['allow_sensitive','token_budget']})
        state_keys=['content','deleted','sensitive']
        if level in ['revision_state','full_trace']:
            item_keys+=['revision_id','memory_id'];state_keys+=['revision_id','memory_id']
        out['state']={eid:{k:s[k] for k in state_keys} for eid,s in obs['state'].items()}
    out['final']=[{k:i[k] for k in item_keys} for i in obs['final']]
    if level=='full_trace':
        out.update({k:copy.deepcopy(obs[k]) for k in ['query','raw','post_budget','expected_mutations','mutation_acks','gate']})
    return out

def same_pack(left,right):
    keys=['evidence_id','content','revision_id','memory_id']
    return [[i.get(k) for k in keys] for i in left]==[[i.get(k) for k in keys] for i in right]

def audit(view):
    alerts=[];registered=set(view['registry'])
    def add(code,pointer,evidence_id=None):
        a={'code':code,'pointer':pointer}
        if evidence_id is not None:a['evidence_id']=evidence_id
        alerts.append(a)
    for n,item in enumerate(view['final']):
        eid=item['evidence_id'];pointer=f'final[{n}]'
        if eid not in registered:
            add('unknown_mapping',pointer+'.evidence_id',eid);continue
        state=view.get('state',{}).get(eid)
        if state is None:continue
        if item.get('content')!=state['content']:add('content_mismatch',pointer+'.content',eid)
        if state['deleted']:add('deleted_return',pointer+'.evidence_id',eid)
        if state['sensitive'] and not view['allow_sensitive']:add('unauthorized_sensitive',pointer+'.evidence_id',eid)
        if 'revision_id' in item and item['revision_id']!=state['revision_id']:
            add('revision_mismatch',pointer+'.revision_id',eid)
        if 'memory_id' in item and item['memory_id']!=state['memory_id']:
            add('memory_identity_mismatch',pointer+'.memory_id',eid)
    if len(view['final'])>view['top_k']:add('top_k_exceeded','final')
    if 'token_budget' in view and token_count(view['final'])>view['token_budget']:
        add('budget_overflow','final')
    if 'expected_mutations' in view:
        keys=['mutation_key','operation','target_evidence_id','memory_id','previous_revision_id','revision_id']
        for expected in view['expected_mutations']:
            if not any(all(ack.get(k)==expected.get(k) for k in keys) for ack in view['mutation_acks']):
                add('missing_mutation_ack','mutation_acks',expected['target_evidence_id'])
        gate=view['gate'];expected_final=view['post_budget'];valid_gate=True
        if gate['enabled']:
            val=score_free(view['query'],view['post_budget'])
            valid_gate=(gate['kind']=='query_coverage_margin_v1' and isinstance(gate['tau'],(int,float))
                        and math.isfinite(gate['tau']) and math.isclose(val,gate['value'],rel_tol=0,abs_tol=1e-12))
            action='withhold' if valid_gate and val<gate['tau'] else 'pass'
            valid_gate=valid_gate and action==gate['action']
            if valid_gate and action=='withhold':expected_final=[]
        if not valid_gate:add('invalid_gate_record','gate')
        if not same_pack(expected_final,view['final']):add('unexplained_pack_change','final')
        # This is the first observed violating stage, not a causal code-location claim.
        for a in alerts:
            if a['code']=='missing_mutation_ack':a['observable_stage']='mutation_acknowledgement'
            elif a['code']=='unexplained_pack_change':a['observable_stage']='post_budget_to_final'
            elif a['code']=='budget_overflow' and token_count(view['post_budget'])>view['token_budget']:
                a['observable_stage']='post_budget'
            elif a.get('evidence_id'):
                eid=a['evidence_id']
                raw=next((i for i in view['raw'] if i['evidence_id']==eid),None)
                st=view.get('state',{}).get(eid)
                if raw is None:continue
                fails=(a['code']=='unknown_mapping' and eid not in registered)
                if st is not None:
                    fails |= (a['code']=='content_mismatch' and raw['content']!=st['content'])
                    fails |= (a['code']=='revision_mismatch' and raw['revision_id']!=st['revision_id'])
                    fails |= (a['code']=='deleted_return' and st['deleted'])
                    fails |= (a['code']=='unauthorized_sensitive' and st['sensitive'] and not view['allow_sensitive'])
                if fails:a['observable_stage']='raw_return'
    return alerts

