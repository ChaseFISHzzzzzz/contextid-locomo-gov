import json
import subprocess
from pathlib import Path
import pytest
from contextid_eval.schema import validate, rows
from contextid_eval.label_isolation import isolate
from contextid_eval.metrics import compute, preference

ROOT = Path(__file__).resolve().parents[1]

def cli(*args):
    return json.loads(subprocess.check_output(args, cwd=ROOT, text=True))

def test_records():
    rec = dict(memory_id="m", text="hello", revision_id=3, status="active",
               tombstone=False, sensitivity="work", gold=True)
    assert validate(rec) == rec
    with pytest.raises(ValueError):
        validate(dict(rec, revision_id=True))
    visible, mapping = isolate([rec])
    assert set(visible[0]) == {"memory_id","text"}
    assert mapping[visible[0]["memory_id"]] == ("m",3)
    assert validate(visible[0], stateless=True)
    assert "gold" not in isolate([rec],stateless=False)[0][0]

def test_eval():
    result = cli("contextid-eval","--split","locomo_gov_demo","--preds",
                 "runs/sample_bm25_struct.jsonl","--metrics","R@1,P1,P2,P4")
    assert result["synthetic_demo"]
    assert result["metrics"] == {"R@1":1,"P1":0,"P2":0.5,"P4a":0,"P4b":0}

def test_conflicts():
    result = cli("contextid-eval","--split","bidirectional_demo","--preds",
                 "runs/sample_bidirectional.jsonl","--metrics","Recall@3,BiPref@3")
    assert result["metrics"] == {"Recall@3":1,"BiPref@3":0.5}
    assert preference(["n"],"n","o")
    assert not preference(["a","b","c","n"],"n","o")

@pytest.mark.parametrize("level,n", [("L1",0),("L2",0),("L3",1),("L4",1)])
def test_audit(level,n):
    report = cli("contextid-audit","--level",level,"--logs","runs/sample_audit_trace.jsonl")
    assert report["flagged"] == n
    if level=="L4":
        assert report["alerts"]["demo-1"][0]["observable_stage"] == "raw_return"

def test_incomplete():
    with pytest.raises(ValueError):
        compute({"a":{}},{},["P1"])

def test_duplicate(tmp_path):
    f = tmp_path/"bad.jsonl"
    f.write_text('{"case_id":"x"}\n'*2)
    with pytest.raises(ValueError):
        rows(f)

def test_denominators():
    gold = dict(answerable=True,gold_ids=["v2"],stale_ids=["v1"],forbidden_ids=[])
    labels = {"a":gold, "b":dict(gold,answerable=False,gold_ids=[],forbidden_ids=["u"])}
    pred = {"a":{"evidence_ids":[]},"b":{"evidence_ids":["u"]}}
    assert compute(labels,pred,["P1","P4","R@3"]) == {"P1":.5,"P4a":1,"P4b":1,"R@3":0}

def test_conversation_macro():
    from contextid_eval.metrics import conversation_scores
    labels={i:dict(answerable=True,gold_ids=["x"],forbidden_ids=[],stale_ids=[],
                   conversation_id=g) for i,g in enumerate(["a","a","b"])}
    preds={i:dict(evidence_ids=["x"] if i<2 else []) for i in labels}
    assert compute(labels,preds,["R@1"])["R@1"] == 2/3
    assert conversation_scores(labels,preds,["R@1"])[1]["R@1"] == .5
    with pytest.raises(ValueError):
        conversation_scores(labels,preds,["P4a"])

def test_r1_macro():
    result = cli("contextid-eval","--split","r1_test","--preds",
                 "runs/r1_wording_shift/bm25-struct.jsonl","--metrics","R@1,P1,P2,P4",
                 "--average","conversation")
    assert result["n"]==366
    assert result["metrics"]["R@1"]==pytest.approx(.60878707214)
