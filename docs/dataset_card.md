# Dataset card
Intended use: offline comparisons of retrieval, state filtering and evidence logging. No personal profiling or production privacy certification.

* Templates contain 40 development and 200 test cases across ten controlled families. Each case includes ordered operations, query policy and evaluation labels. Synthetic credentials have no operational use.
* R1 contains 184 development cases and 366 test cases across three and seven conversations respectively. Multiple interventions share questions. Treat conversations as clusters. The sensitivity rules and simulated changes do not establish speaker intent. The twelve wording pairs are a diagnostic subset. runs/stress contains rankings, not the original pair texts.
* M and L are selected conflict probes from MemoryAgentBench and LongMemEval-S. Rank files capture 264 and 49 pairs per pool, not independent new observations at each pool size. The latter excludes one overlong case. These scores do not estimate natural update prevalence.
* The hard probes compare paired variants across six synthetic families. Performance can depend on templates. The audit traces use per-case surrogate tokens preserving lexical overlap and original token budgets. They contain 80 injected faults and 20 controls.

Obtain [LoCoMo](https://github.com/snap-research/locomo), [LongMemEval](https://github.com/xiaowu0162/LongMemEval) and [MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) separately under their respective terms. Preserve LoCoMo noncommercial restrictions. No upstream corpus or model weights are included.
