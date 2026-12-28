# Paired experiments

Run `python scripts/paired/replay.py` from the project root. This CPU-only replay recomputes [summary.json](../runs/paired/summary.json) from 216 reader outputs and 100 mixed-write rankings. No provider access is needed. The text-free records retain answer and reference digests for equality checking, citation positions, write counts and ranked source slots. Digests do not protect short answers against guessing. Do not use this format for personal data.

## Reader experiment

All 36 unfiltered hybrid R1 top-five hits with violations contain an obsolete source turn. All current items are first and repeat the answer. No explicit revocation notice accompanied the pack. Each model answered the same query in three conditions: original, remove and renumber, or replace the stale text with a neutral marker padded to the original serialized user-message length in o200k_base. The provider tokenizers may differ. Masking is a position control. It also introduces a visible marker. Exact match compares case-folded Unicode word sequences. Reported citations are self-reports, not causal evidence of use.

| Reader | Exact original / removed / masked | Stale cited | Exact and stale | Exact McNemar p, original vs removed |
|---|---|---:|---:|---:|
| Qwen-Plus | 32 / 34 / 33 | 19 | 17 | 0.500 |
| DeepSeek-V4-Pro | 30 / 31 / 31 | 23 | 20 | 1.000 |

All counts are out of 36. Tests are descriptive, unadjusted and treat questions as independent despite seven shared conversations. Zero stale citations after removal is structural.

## Mixed writes

Sample 50 of 264 M100 pairs without replacement with Python seed 20261228. Insert in chronological order. Swap the two target texts in reverse. Compare the archived offline run to Qwen-Plus extraction on the two conflict writes only. The other 98 use infer=false. The local Mem0 2.0.20 run used BGE and Qdrant without fastembed BM25 or spaCy. This is not an all-online deployment.

Forward top-three hits by **write origin** fell from 50 to 36 (two-sided exact paired p=0.000122). Bidirectional source wins were 0 and 1 (p=1). Only 38 pairs produced output for both writes in both directions, with zero wins. Eleven of 100 second writes yielded no records. In 43, some second-write text contained the substring “contradict”. Write origin is a proxy: in forward pair 205 a second-write output repeated the old value. Do not interpret the proxy as factual correctness.

## Optional fresh inference

Run outside the checkout in a new private directory. Use Python 3.12, pyarrow, tiktoken, mem0ai==2.0.20, numpy, onnxruntime and tokenizers. Obtain MemoryAgentBench Conflict Resolution parquet as fact.pq (digest checked by pool.py). Obtain the BGE snapshot in [baseline setup](../baselines/README.md) and rebuild R1 with full_run. Set ROOT to the absolute checkout directory, R1 to the rebuilt data directory and BGE_SNAPSHOT to the model directory containing tokenizer.json and onnx/model.onnx.

```bash
python "$ROOT/scripts/paired/pool.py"
python "$ROOT/scripts/paired/prepare.py" "$R1" "$R1/full_run"
python "$ROOT/scripts/paired/run.py"
```

The last command performs an offline two-direction plumbing check with a stub. No synthetic result enters replay. For a separate paid replication only, with permission to send source material to DashScope Beijing, run:

```bash
python "$ROOT/scripts/paired/run.py" --paid
python "$ROOT/scripts/paired/project.py" . projected
FRESH="$PWD/projected"
cd "$ROOT"
python scripts/paired/replay.py "$FRESH"
```

Set DASHSCOPE_API_KEY privately or use the hidden prompt. Up to 445 requests including retries for 416 planned calls. Keep local logs private. The API aliases were used on 2026-12-28 with temperature zero and reasoning disabled. Changing provider weights, extraction prompts, dates, tokenization or optional retrieval components can change results. The offline comparison uses the frozen rankings under runs/conflicts.
