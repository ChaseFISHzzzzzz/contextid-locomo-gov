import argparse
import json
from pathlib import Path
from .metrics import compute, conversation_scores
from .schema import rows
from .audit import audit, project, LEVELS

def evaluate():
    parser = argparse.ArgumentParser(description="Score evidence rankings against a separate label file.")
    parser.add_argument("--split", required=True, help="Split name or path to gold JSONL")
    parser.add_argument("--preds", required=True)
    parser.add_argument("--average", choices=["pooled","conversation"], default="pooled")
    parser.add_argument("--metrics", required=True)
    a = parser.parse_args()
    try:
        path = Path(a.split) if a.split.endswith(".jsonl") else Path("data")/(a.split+".jsonl")
        demo = a.split in ("locomo_gov_demo","bidirectional_demo")
        if demo:
            path = Path("tests/fixtures")/(a.split+".jsonl")
        if a.split=="locomo_gov_test" and not path.exists():
            parser.error("Missing original 385 test labels. For synthetic examples use --split locomo_gov_demo")
        if a.split=="r1_test":
            path=Path("data/r1_wording_shift/test.jsonl")
        labels = rows(path)
        if a.split=="locomo_gov_test" and len(labels)!=385:
            parser.error("Expected 385 original test labels")
        args = labels, rows(a.preds), [x.strip() for x in a.metrics.split(",")]
        scores = conversation_scores(*args)[1] if a.average=="conversation" else compute(*args)
        print(json.dumps(dict(average=a.average, split=a.split, labels=str(path), synthetic_demo=demo,
                              n=len(labels), metrics=scores)))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))

def diagnose():
    parser = argparse.ArgumentParser(description="Inspect audit traces without fault labels.")
    parser.add_argument("--level", choices=["L1","L2","L3","L4"], required=True)
    parser.add_argument("--logs", required=True)
    a = parser.parse_args()
    try:
        observations = rows(a.logs, "audit_id")
        level = LEVELS[int(a.level[1])-1]
        reports = {k:audit(project(v,level)) for k,v in observations.items()}
        print(json.dumps(dict(level=a.level, n=len(reports), flagged=sum(map(bool,reports.values())),
                              alerts=reports)))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
