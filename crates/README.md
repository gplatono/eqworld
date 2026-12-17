# Rust Extension Workspace (Future Scale-Up)

When we move from rapid prototyping to long RL / self-play searches, the hot inner loops move here with **zero API changes** in Python.

## Migration Contract

1. Implement the core engine in `eqworld-core` (pure Rust, no Python deps):
   - Direct `egg` / `egglog` in-process equational saturation & proof DAG extraction.
   - Bitpacked/SIMD finite Cayley-table model search & affine $\mathbb{Z}/m\mathbb{Z}$ checker.
   - Canonical term hashing & batch graph tensor packing.
2. Expose Python bindings in `eqworld-py` (`pyo3` + `maturin`) as module `eqworld._native` matching:
   - `eqworld.core.protocols.ProverBackend`
   - `eqworld.core.protocols.RefuterBackend`
3. Uncomment `[tool.maturin]` in root `pyproject.toml` and run `uv run maturin develop --release`.
4. `eqworld.backends.default_prover()` and `default_refuter()` automatically detect and use `eqworld._native`.
