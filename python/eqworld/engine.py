"""High-level WorldEngine unifying Prover, Refuter, GraphState, and ConceptLibrary."""

from __future__ import annotations

import time
from collections.abc import Sequence

from eqworld.backends import default_prover, default_refuter
from eqworld.core.protocols import ProverBackend, RefuterBackend
from eqworld.core.types import (
    Equation,
    ProofResult,
    QueryResult,
    RefutationResult,
    Status,
    Term,
    Theory,
)
from eqworld.graph.state import GraphState, build_egraph_state, build_problem_graph
from eqworld.library.concepts import ConceptLibrary, DerivedOperator, InvariantFamily


class WorldEngine:
    """Unified formal environment for equational proving, refutation, and concept discovery."""

    def __init__(
        self,
        prover: ProverBackend | None = None,
        refuter: RefuterBackend | None = None,
        library: ConceptLibrary | None = None,
    ) -> None:
        self.prover: ProverBackend = prover or default_prover()
        self.refuter: RefuterBackend = refuter or default_refuter()
        self.library: ConceptLibrary = library or ConceptLibrary()

    def prove(
        self,
        theory: Theory,
        target: Equation,
        *,
        max_iters: int = 8,
        max_nodes: int = 50_000,
        bridge_terms: Sequence[Term] = (),
        use_library: bool = True,
        capture_egraph: bool = False,
    ) -> ProofResult:
        derived_ops = tuple(self.library.derived_ops) if use_library else ()
        return self.prover.prove(
            theory,
            target,
            max_iters=max_iters,
            max_nodes=max_nodes,
            bridge_terms=bridge_terms,
            derived_ops=derived_ops,
            capture_egraph=capture_egraph,
        )

    def refute(
        self,
        theory: Theory,
        target: Equation,
        *,
        max_domain_size: int = 4,
        max_modulus: int = 7,
        use_library: bool = True,
    ) -> RefutationResult:
        invariants = tuple(self.library.invariant_families) if use_library else ()
        return self.refuter.refute(
            theory,
            target,
            max_domain_size=max_domain_size,
            max_modulus=max_modulus,
            extra_invariants=invariants,
        )

    def query(
        self,
        theory: Theory,
        target: Equation,
        *,
        refute_first: bool = True,
        max_iters: int = 6,
        max_nodes: int = 30_000,
        max_domain_size: int = 4,
        max_modulus: int = 7,
        bridge_terms: Sequence[Term] = (),
        capture_egraph: bool = False,
    ) -> QueryResult:
        """Run the dual oracle on `theory ⊢ target?`.

        By default runs the fast semantic refuter first (since most random pairs
        in equational spaces are non-implications) before invoking e-graph saturation.
        """
        t0 = time.perf_counter()

        if target.is_tautology():
            proof = ProofResult(
                status=Status.PROVED,
                iterations=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.prover.name,
                saturated=True,
            )
            return QueryResult(status=Status.PROVED, proof=proof, elapsed_ms=proof.elapsed_ms)

        if refute_first:
            ref = self.refute(
                theory,
                target,
                max_domain_size=max_domain_size,
                max_modulus=max_modulus,
            )
            if ref.status == Status.REFUTED:
                return QueryResult(
                    status=Status.REFUTED,
                    refutation=ref,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            proof = self.prove(
                theory,
                target,
                max_iters=max_iters,
                max_nodes=max_nodes,
                bridge_terms=bridge_terms,
                capture_egraph=capture_egraph,
            )
            return QueryResult(
                status=proof.status,
                proof=proof,
                refutation=ref,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        proof = self.prove(
            theory,
            target,
            max_iters=max_iters,
            max_nodes=max_nodes,
            bridge_terms=bridge_terms,
            capture_egraph=capture_egraph,
        )
        if proof.status == Status.PROVED:
            return QueryResult(
                status=Status.PROVED,
                proof=proof,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        ref = self.refute(
            theory,
            target,
            max_domain_size=max_domain_size,
            max_modulus=max_modulus,
        )
        return QueryResult(
            status=ref.status,
            proof=proof,
            refutation=ref,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def encode_problem_graph(
        self,
        theory: Theory,
        target: Equation,
        *,
        num_workspace_nodes: int = 2,
    ) -> GraphState:
        return build_problem_graph(
            theory,
            target,
            library=self.library,
            num_workspace_nodes=num_workspace_nodes,
        )

    def encode_egraph(self, proof: ProofResult, *, num_workspace_nodes: int = 2) -> GraphState:
        if not proof.witness_json:
            raise ValueError("ProofResult has no witness_json; call prove(..., capture_egraph=True)")
        return build_egraph_state(proof.witness_json, num_workspace_nodes=num_workspace_nodes)

    def add_derived_op(self, op: DerivedOperator) -> None:
        self.library.add_derived_op(op)

    def add_invariant_family(self, family: InvariantFamily) -> None:
        self.library.add_invariant_family(family)
