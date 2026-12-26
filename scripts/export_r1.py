"""Export only opaque evidence references and labels. No conversation text."""
from pathlib import Path
import argparse, json, math
from contextid_eval.schema import rows
from contextid_eval.metrics import compute

parser = argparse.ArgumentParser()
parser.add_argument("archive",type=Path)
parser.add_argument("--ce-cache",type=Path)
args = parser.parse_args()
base = args.archive
cases = rows(base/"cases.jsonl")
def save(path, data, fields):
    with open(path,"w",encoding="utf8") as f:
        for row in data:
            print(json.dumps({k:row[k] for k in fields},sort_keys=True),file=f)

for split,n in [("dev",184),("test",366)]:
    part = {k:v for k,v in cases.items() if v["split"]==split}
    if len(part)!=n:
        raise ValueError("unexpected R1 split")
    save(f"data/r1_wording_shift/{split}.jsonl",part.values(),
         "case_id conversation_id answerable gold_ids forbidden_ids stale_ids".split())
labels=part
ref=json.loads((base/"full_run/summary.json").read_text())
mapping={"R@1":"r1","R@5":"r5","P1":"p1","P2":"p2","P4a":"missed","P4b":"over"}
for name in ref:
    path=base/"full_run"/(name+".jsonl")
    preds={i:r for i,r in rows(path).items() if r["split"]=="test"}
    metrics=compute(labels,preds,list(mapping))
    for k,v in metrics.items():
        if not math.isclose(v,ref[name][mapping[k]],abs_tol=1e-12):
            raise ValueError((name,k,v))
    save(f"runs/r1_wording_shift/{name}.jsonl",preds.values(),["case_id","evidence_ids"])
if args.ce_cache:
    cache=json.loads(args.ce_cache.read_text())
    for mode in ["text","struct"]:
        pred=rows(base/f"full_run/hybrid-{mode}.jsonl")
        for i,r in pred.items():
            logits=[cache[json.dumps([cases[i]["query"],t])] for t in r["texts"]]
            if max(logits,default=-100)<6.6170082092285165:
                r["evidence_ids"]=[]
        save(f"runs/r1_wording_shift/hybrid-{mode}-ce.jsonl",
             [pred[i] for i in labels],["case_id","evidence_ids"])
print(len(ref),"archived systems checked")
