"""Run from repository root after installation."""
import csv
from pathlib import Path
from contextid_eval.schema import rows
from contextid_eval.metrics import compute, conversation_scores

labels = rows("data/r1_wording_shift/test.jsonl")
dev = rows("data/r1_wording_shift/dev.jsonl")
groups = {v["conversation_id"] for v in labels.values()}
if len(labels)!=366 or len(groups)!=7 or groups.intersection(r["conversation_id"] for r in dev.values()):
    raise ValueError("invalid R1 held-out test set")
metrics = ["R@1","R@3","R@5","P1","P2","P4a","P4b"]
with open("runs/summary/r1_conversation.csv","w",newline="") as f:
    out=csv.writer(f)
    out.writerow(["system","group","n","answerable","withhold",*metrics])
    for path in sorted(Path("runs/r1_wording_shift").glob("*.jsonl")):
        pred=rows(path)
        detail,macro=conversation_scores(labels,pred,metrics)
        for group,scores in [*detail.items(),("pooled",compute(labels,pred,metrics)),("macro",macro)]:
            subset=[v for v in labels.values() if group not in groups or v["conversation_id"]==group]
            yes=sum(v["answerable"] for v in subset)
            out.writerow([path.stem,group,len(subset),yes,len(subset)-yes,*[scores[k] for k in metrics]])
