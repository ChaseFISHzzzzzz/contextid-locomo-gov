import json,subprocess,sys
from pathlib import Path
def test_replay():
    got=json.loads(subprocess.check_output([sys.executable,'scripts/paired/replay.py']))
    assert got==json.loads(Path('runs/paired/summary.json').read_text())
    assert got['mem0']['complete_pairs']==38
    assert got['qwen-plus']['original']['exact_with_stale']==17
    assert got['deepseek-v4-pro']['original']['exact_with_stale']==20
def test_alias():
    assert json.loads(subprocess.check_output(['contextid-eval','--split','locomo_gov_test','--preds','runs/r1_wording_shift/hybrid-none.jsonl','--metrics','R@1']))['n']==366
