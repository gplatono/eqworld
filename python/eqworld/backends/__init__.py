"""Swappable execution backends with automatic Rust (`eqworld._native`) dispatch."""

from __future__ import annotations

from eqworld.backends.egglog_prover import EgglogProverBackend
from eqworld.backends.model_refuter import ModelRefuterBackend
from eqworld.core.protocols import ProverBackend, RefuterBackend

try:
    from eqworld import _native  # type: ignore[attr-defined]

    HAS_NATIVE_RUST = True
except ImportError:
    _native = None
    HAS_NATIVE_RUST = False


def default_prover() -> ProverBackend:
    """Return the fastest available prover backend (Rust if compiled, else egglog-python)."""
    if HAS_NATIVE_RUST and hasattr(_native, "RustProverBackend"):
        return _native.RustProverBackend()
    return EgglogProverBackend()


def default_refuter() -> RefuterBackend:
    """Return the fastest available refuter backend (Rust if compiled, else Python/NumPy)."""
    if HAS_NATIVE_RUST and hasattr(_native, "RustRefuterBackend"):
        return _native.RustRefuterBackend()
    return ModelRefuterBackend()


__all__ = [
    "HAS_NATIVE_RUST",
    "EgglogProverBackend",
    "ModelRefuterBackend",
    "default_prover",
    "default_refuter",
]
