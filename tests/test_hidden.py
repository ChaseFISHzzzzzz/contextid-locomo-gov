from contextid_eval.metrics import compute
def test_hidden():
    labels={i:dict(answerable=True,gold_ids=['a'],forbidden_ids=[],stale_ids=['b']) for i in range(3)}
    preds={i:dict(evidence_ids=v) for i,v in enumerate([['a','b'],['a'],[]])}
    assert compute(labels,preds,['SafeHit@5','HVR@5'])=={'SafeHit@5':1/3,'HVR@5':.5}
