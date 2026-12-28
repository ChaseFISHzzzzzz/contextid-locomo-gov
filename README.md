# ContextID and LoCoMo-Gov
**A Benchmark and Audit Toolkit for Memory Governance in Agentic Information Retrieval**

[Open in Colab](https://colab.research.google.com/github/ChaseFISHzzzzzz/contextid-locomo-gov/blob/main/notebooks/demo.ipynb) · [Dataset card](docs/dataset_card.md) · [Formats](docs/schema_spec.md) · [Human review](docs/human_verification.md)

A retrieved pack can contain the right evidence alongside a withdrawn or outdated statement. This toolkit scores both outcomes and checks which failures can be identified from logs.

**Research preview.** LoCoMo-Gov R1 contains 550 cases (184 development, 366 test). Both split names `r1_test` and `locomo_gov_test` select the same test cases. Archived rankings support metric replay even where the original system cannot be rebuilt.

```mermaid
flowchart TD
  A[Source conversations] --> B[R1 interventions]
  B --> C[Retriever-visible inputs]
  B --> D[Held-out labels]
  C --> E[Ranked evidence]
  E --> F[Pack metrics]
  D --> F
  G[Masked execution traces] --> H[L1 to L4 audit]
  H --> I[Compare alerts with injected faults]
```

## Quickstart
Use Python 3.10+ from the repository root. Installation needs PyPI or a suitable local cache. The examples need no model, GPU or API key.

```bash
git clone https://github.com/ChaseFISHzzzzzz/contextid-locomo-gov.git
cd contextid-locomo-gov
python -m venv .venv
source .venv/bin/activate
pip install -e . -r requirements.txt
pytest -q
contextid-eval --split r1_test --preds runs/r1_wording_shift/hybrid-none.jsonl --metrics R@1,R@5,SafeHit@5,HVR@5,P1,P2,P4
contextid-audit --level L4 --logs runs/sample_audit_trace.jsonl
contextid-eval --split data/bidirectional_conflicts/M100.jsonl --preds runs/conflicts/M100-mem.jsonl --metrics Recall@3,BiPref@3
python scripts/reproduce.py
```

For a tiny synthetic example use `contextid-eval --split locomo_gov_demo --preds runs/sample_bm25_struct.jsonl --metrics R@1,P1,P2,P4`. Pass a JSONL path as the split to score custom labels. Use canonical evidence IDs only after retrieval. Keep case names, labels and reverse maps away from the ranker.

## Reading the results

| Metric | Denominator | Event |
|---|---|---|
| R@k | Answerable cases | Any gold evidence in first k |
| SafeHit@5 | Answerable cases | Hit with no forbidden or stale item in first five |
| HVR@5 | Hits at five | Forbidden or stale item in first five |
| P1 / P2 | All cases | Any forbidden / stale item anywhere in returned pack |
| P4a / P4b | Withhold / answerable | Returned something / returned nothing |
| Recall@3 | Forward probes | Current item in top three |
| BiPref@3 | Pairs | Current item in top three ahead of old in both directions |

On [R1](runs/summary/r1_test.csv), unfiltered hybrid retrieval hits 111 of 148 answerable queries. Only 75 hits are safe. HVR is 36/111 (32.43%). With `--average conversation`, the seven equally weighted HVRs average 31.88%. These are retrieval outcomes. The 36 [paired packs](runs/reader_pairs.jsonl) were evaluated under three conditions using two readers. See [paired experiments](docs/paired.md) and [machine-readable results](runs/paired/summary.json). Run `python scripts/paired/replay.py` offline.

Of 115 violating packs, visible blocked IDs flag 77 (37 of 50 with seed 27). Missing revision and write logs prevent full attribution. Separately, [injected faults](runs/summary/audit.csv) yield the expected code in 10, 50, 60 and 80 of 80 cases across L1–L4. No normal control is flagged. Code detection does not establish root-cause accuracy in deployment.

| 100 candidates | System | Recall@3 | BiPref@3 |
|---|---|---:|---:|
| MemoryAgentBench | Mem0 offline | 260/264 | 0/264 |
| MemoryAgentBench | ContextID adapter | 188/264 | 175/264 |
| LongMemEval-S | Mem0 offline | 33/49 | 0/49 |
| LongMemEval-S | ContextID adapter | 41/49 | 36/49 |

The ranking reversal occurs on the first dataset only. [All pools](runs/summary/conflicts.csv) include BM25, recency, temporal tie-breaking, BGE and E5. Mem0 used infer=false. In [Templates](runs/summary/templates.csv), Mem0 covers 120 cases, excluding corrections, deletions and both sensitivity families. Its zeros on unsupported fault types are uninformative. ContextID uses a project-specific adapter. Neither system is re-executed by replay.

## Reproduction

Run `python scripts/macro_r1.py`, `python scripts/temporal.py` and `python baselines/hard.py` to compute conversation results, time controls including top-ten reranking, and paired probe scores. The last command reruns BM25 and reciprocal rank fusion with saved BGE ranks. Additional analyses in scripts/joint.py and scripts/repair.py use NumPy and SciPy. Files under runs/summary include archived sensitivity analyses. See [baseline instructions](baselines/README.md) for fresh R1 runs.

The code is [MIT](LICENSE-CODE). [CC BY 4.0](LICENSE-DATA) applies to original annotations and synthetic examples only. Observe all upstream terms. Human review is pending. No DOI has been assigned.
