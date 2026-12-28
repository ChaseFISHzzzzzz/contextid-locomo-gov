import os
from pathlib import Path
SNAPSHOT=Path(os.environ["BGE_SNAPSHOT"])
QUERY_PREFIX='Represent this sentence for searching relevant passages: '
MAX_LENGTH=512
DIMENSION=384
_STATE=None

def _load():
    global _STATE
    if _STATE is None:
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
        os.environ['TOKENIZERS_PARALLELISM']='false'
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        ort.disable_telemetry_events()
        tokenizer=Tokenizer.from_file(str(SNAPSHOT/'tokenizer.json'))
        tokenizer.enable_truncation(max_length=MAX_LENGTH)
        tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
        options=ort.SessionOptions()
        options.intra_op_num_threads=4
        options.inter_op_num_threads=1
        session=ort.InferenceSession(str(SNAPSHOT/'onnx/model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
        _STATE=(np,tokenizer,session)
    return _STATE

def embed_texts(texts,is_query=False,batch_size=32):
    texts=list(texts)
    if any(not isinstance(x,str) for x in texts):
        raise TypeError('texts must contain strings')
    if not texts:
        return []
    if not isinstance(batch_size,int) or batch_size<=0:
        raise ValueError('batch_size must be a positive integer')
    np,tokenizer,session=_load()
    names={x.name for x in session.get_inputs()}
    output=[]
    for first in range(0,len(texts),batch_size):
        batch=texts[first:first+batch_size]
        if is_query:
            batch=[QUERY_PREFIX+t for t in batch]
        encodings=tokenizer.encode_batch(batch,add_special_tokens=True)
        arrays={'input_ids':np.asarray([e.ids for e in encodings],dtype=np.int64),
                'attention_mask':np.asarray([e.attention_mask for e in encodings],dtype=np.int64),
                'token_type_ids':np.asarray([e.type_ids for e in encodings],dtype=np.int64)}
        values=session.run(None,{k:v for k,v in arrays.items() if k in names})
        hidden=next((a for a in values if len(a.shape)==3 and a.shape[-1]==DIMENSION),None)
        if hidden is None:
            raise RuntimeError('Expected last hidden-state output was not found')
        vectors=hidden[:,0,:]
        norms=np.linalg.norm(vectors,axis=1,keepdims=True)
        if np.any(norms<=0) or not np.isfinite(vectors).all():
            raise RuntimeError('Model produced a nonfinite or zero embedding')
        output.extend((vectors/norms).astype(np.float32).tolist())
    return output
