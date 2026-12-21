# Contributing to Farai

Thank you for your interest in contributing to **Farai** (`FaraiForCausalLM`)!

## Core Design Principles

1. **Strictly Tokenizer-Agnostic**: Never hard-code a single tokenizer library or fixed vocabulary IDs into core modules. All tokenization bridges must go through `farai.tokenizer.TokenizerAdapter` / `FaraiSpecialTokens`.
2. **Minimal Core Dependencies**: Core `farai` depends only on `torch` and `numpy`. Optional ecosystem integrations (`safetensors`, `transformers`, `pyarrow`, `tensorboard`, `wandb`, `lm-eval`) must be imported lazily with helpful error messages.
3. **Mathematical & Graph Discipline**: Preserve exact equivalence guarantees (e.g., packed `document_ids` zero cross-document leakage, lossless speculative KV rollback, bit-for-bit LoRA merge equivalence, and `torch.compile` friendliness).
4. **Zero Regressions**: All existing architectural tests in `tests/test_farai.py` and production tests in `tests/test_farai_production.py` must pass on every PR.

## Development Setup

Fork the repository on GitHub first, then clone your fork:

```bash
git clone [https://github.com/](https://github.com/)<your-username>/farai-architecture.git
cd farai-architecture
pip install -e ".[all,dev]"
```

## Running Tests & Benchmarks

```bash
# Run full test suite (core invariants + production stack)
pytest -v

# Run end-to-end demo & benchmark
python scripts/demo_end_to_end.py
python scripts/benchmark.py
```

## Submitting a Pull Request

1. Create a feature branch from your fork (`git checkout -b feat/my-feature`).
2. Write clear, focused tests covering new functionality and edge cases.
3. Run `pytest` and `ruff check farai tests scripts`.
4. Open a Pull Request describing the motivation, design, and verification results.
