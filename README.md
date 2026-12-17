# eqworld

A fast, formal **Equational & Invariant Discovery World** designed for researching:
1. **Supra-human conceptual abstraction discovery** (Wake-Sleep derived operators, lemmas, and algebraic invariants).
2. **Non-language reasoning chains** (recurrent latent / graph-native policies trained purely against formal verifiers).

## Architecture (Python-first, Rust-ready)

This repo follows the standard `maturin` hybrid Python/Rust layout so we can iterate rapidly in Python (`egglog-python` + NumPy/PyTorch) and swap hot paths to compiled Rust (`crates/eqworld-core` + PyO3 `crates/eqworld-py`) without changing any higher-level code.

```text
eqworld/
├── python/eqworld/
│   ├── core/          # Canonical magma AST, immutable types, backend Protocols
│   ├── backends/      # egglog prover + finite/affine/syntactic model refuter (auto-dispatches to Rust `_native` when present)
│   ├── graph/         # Non-language heterogeneous graph state representation
│   ├── library/       # Derived operators & reusable invariant families (Wake-Sleep foundation)
│   ├── benchmark/     # Implication matrix generator & evaluation harness
│   └── engine.py      # High-level WorldEngine orchestrating prover, refuter, graph & library
├── crates/
│   ├── eqworld-core/  # Future pure-Rust e-graph & bitmask/SIMD model checker
│   └── eqworld-py/    # Future PyO3 bindings exposing `eqworld._native`
├── scripts/           # CLI smoke tests & benchmark runners
└── tests/             # Unit & integration tests (backend-agnostic)
```

## Quick Start

```powershell
uv sync --extra dev
uv run pytest
uv run python scripts/run_smoke_bench.py
```

## Roadmap

- **Milestone 1 (Current):** `WorldEngine` (`egglog-python` prover + finite/affine/syntactic refuter), canonical magma law enumerator, non-language graph state export, and implication benchmark matrix.
- **Milestone 2:** Graph state PyTorch datasets, Wake-Sleep derived-operator & lemma extractor, invariant-family discovery.
- **Milestone 3:** Recurrent Latent Graph Transformer vs. 1D token CoT head-to-head + SAE mechanistic interpretability on latent thought trajectories.
- **Scale-Up (Rust):** Implement `crates/eqworld-core` + `crates/eqworld-py` behind `eqworld.core.protocols` and flip `pyproject.toml` to `maturin`.
