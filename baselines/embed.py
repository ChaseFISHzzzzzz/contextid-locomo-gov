"""Recompute R1 embeddings locally with the pinned BGE ONNX model."""
from pathlib import Path
import argparse, datetime, hashlib, json, os

ROOT=Path(__file__).resolve().parent
REVISION='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'
PREFIX='Represent this sentence for searching relevant passages: '
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True,help='A new output directory')
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--smoke-check',action='store_true',help='Check four source texts against saved vectors, without rebuilding the full cache')
    a=p.parse_args()
    if a.output.exists(): raise SystemExit('Output already exists; choose a new directory.')
    if a.batch_size<1: raise SystemExit('Batch size must be positive.')
    os.environ['TOKENIZERS_PARALLELISM']='false'
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    ort.disable_telemetry_events()
    snapshot=ROOT/'models/models--BAAI--bge-small-en-v1.5/snapshots'/REVISION
    tokenizer=Tokenizer.from_file(str(snapshot/'tokenizer.json'))
    tokenizer.enable_truncation(max_length=512); tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
    options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(snapshot/'onnx/model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    names={i.name for i in session.get_inputs()}
    def encode(texts,is_query):
        encoded=tokenizer.encode_batch([PREFIX+t if is_query else t for t in texts],add_special_tokens=True)
        feed={k:np.asarray(v,dtype=np.int64) for k,v in {'input_ids':[e.ids for e in encoded],'attention_mask':[e.attention_mask for e in encoded],'token_type_ids':[e.type_ids for e in encoded]}.items() if k in names}
        hidden=next(v for v in session.run(None,feed) if len(v.shape)==3 and v.shape[-1]==384)
        vectors=hidden[:,0,:];norms=np.linalg.norm(vectors,axis=1,keepdims=True)
        if np.any(norms<=0) or not np.isfinite(vectors).all(): raise ValueError('Invalid embeddings')
        return (vectors/norms).astype(np.float32)
    dataset=ROOT;start=datetime.datetime.now(datetime.timezone.utc).isoformat()
    a.output.mkdir(parents=True)
    if a.smoke_check:
        index=json.loads((dataset/'embeddings/index.json').read_text());old=np.load(dataset/'embeddings/vectors.npy',allow_pickle=False)
        texts=sorted(index['documents'])[:4];diffs={}
        for kind in ['documents','queries']:
            fresh=encode(texts,kind=='queries');expected=np.asarray([old[index[kind][t]] for t in texts])
            diffs[kind]=float(np.max(np.abs(fresh-expected)))
        report={'max_absolute_difference':diffs,'tolerance':1e-6,'passed':max(diffs.values())<=1e-6}
        (a.output/'smoke_check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
        if not report['passed']:raise SystemExit(1)
        return
    cases=[json.loads(s) for s in (dataset/'cases.jsonl').read_text().splitlines()]
    convs=json.loads((dataset/'conversations.json').read_text())
    docs=sorted({d['text'] for ds in convs.values() for d in ds}|{d['text'] for c in cases for d in c['pool_additions']})
    queries=sorted(set(docs)|{c['query'] for c in cases});indices={};vectors=[]
    for kind,texts in [('documents',docs),('queries',queries)]:
        index={}
        for first in range(0,len(texts),a.batch_size):
            batch=texts[first:first+a.batch_size]
            for t,v in zip(batch,encode(batch,kind=='queries')):index[t]=len(vectors);vectors.append(v)
            print(kind,first+len(batch),'/',len(texts),flush=True)
        indices[kind]=index
    np.save(a.output/'vectors.npy',np.asarray(vectors,dtype=np.float32),allow_pickle=False)
    (a.output/'index.json').write_text(json.dumps(indices,ensure_ascii=False))
    report={'model':'BAAI/bge-small-en-v1.5','revision':REVISION,'started_at_utc':start,'finished_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'document_texts':len(docs),'query_texts':len(queries),'shape':[len(vectors),384],'numpy':np.__version__,'onnxruntime':ort.__version__,'scope':'Portable path adaptation; original execution source retained under provenance. Cross-environment bit identity is not assumed.'}
    for name in ['vectors.npy','index.json']:report[name+'_sha256']=hashlib.sha256((a.output/name).read_bytes()).hexdigest()
    (a.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
