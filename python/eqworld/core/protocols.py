"""Backend protocols — the exact seam where Rust (`eqworld._native`) drops in."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from eqworld.core.types import Equation, ProofResult, RefutationResult, Term, Theory

if TYPE_CHECKING:
    from eqworld.library.concepts import DerivedOperator, InvariantFamily


@runtime_checkable
class ProverBackend(Protocol):
    """Formal equational prover interface (Python egglog or Rust core)."""

    name: str

    def prove(
        self,
        theory: Theory,
        target: Equation,
        *,
        max_iters: int = 8,
        max_nodes: int = 50_000,
        bridge_terms: Sequence[Term] = (),
        derived_ops: Sequence[DerivedOperator] = (),
        capture_egraph: bool = False,
    ) -> ProofResult: ...


@runtime_checkable
class RefuterBackend(Protocol):
    """Semantic countermodel / invariant refuter interface (Python or Rust core)."""

    name: str

    def refute(
        self,
        theory: Theory,
        target: Equation,
        *,
        max_domain_size: int = 4,
        max_modulus: int = 7,
        extra_invariants: Sequence[InvariantFamily] = (),
    ) -> RefutationResult: ...
