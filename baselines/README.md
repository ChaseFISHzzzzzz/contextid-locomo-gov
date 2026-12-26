# Rebuilding R1
Use a disposable copy of this directory for generated text. Install numpy, tiktoken (o200k_base), onnxruntime and tokenizers. Place locomo10.json from snap-research/locomo at revision 3eb6f2c here. build_dataset.py checks SHA-256. Run from this directory.

```bash
python build_dataset.py
python build_dataset.py --verify
python evaluate.py --dataset . --lexical-only --output lexical
```

For full retrieval place tokenizer.json and onnx/model.onnx from BAAI/bge-small-en-v1.5 in models/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/ at that revision. Preserve subdirectories. Use fresh output paths.

```bash
python embed.py --output embeddings
python evaluate.py --dataset . --embeddings embeddings --output full_run
python gate.py
```

The optional last command expects ce27.txt (vocab.txt) and ce27.onnx (Xenova/ms-marco-MiniLM-L-6-v2, onnx/model_quantized.onnx, SHA-256 e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe). Delete the local score cache when changing weights. The archived balanced hybrid/text thresholds are 1.0833333333333337 for lexical coverage margin and 6.6170082092285165 for maximum cross-encoder logit. A gate withholds the whole pack below threshold. Oracle and gold variants are diagnostic controls. Use scripts/export_r1.py from the repository root only on a scratch checkout, as it rewrites rankings.

The conflict experiments used offline Mem0 (infer=false, BGE, local Qdrant), a pagination-adjusted ContextID adapter and intfloat/e5-small-v2 via Xenova for E5. Templates used sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 for Mem0. The repository replays their recorded outputs. It does not include a production server, private adapters, conflict text pools or a turnkey rebuild of those runs. Files ending in -ext and -both contain explicit-update and append-only outputs respectively.
