"""egglog-python equational saturation prover backend.

Compiles arbitrary magma theories (including bare-variable and unbound-variable
axioms, bridge/cut terms, and invented DerivedOperators) into sound egglog v14
rules and executes bounded e-graph saturation with early termination.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING

import egglog.bindings as eb

from eqworld.core.types import Equation, ProofResult, Status, Term, Theory, Var

if TYPE_CHECKING:
    from eqworld.library.concepts import DerivedOperator


def _emit_directional_rule(lhs: Term, rhs: Term) -> str:
    """Compile a directed equational rewrite `lhs -> rhs` into a sound egglog rule.

    Handles bare-variable LHS (`x -> ...`) and extra variables appearing only on
    RHS (`... -> ... y ...`) by binding them to `(Active Term)` so every rule is
    syntactically valid in egglog and stays bounded during saturation.
    """
    lhs_vars = lhs.var_set()
    rhs_vars = rhs.var_set()
    extra_vars = sorted(rhs_vars - lhs_vars)

    clauses: list[str] = []
    if isinstance(lhs, Var):
        clauses.append(f"(Active v{lhs.idx})")
        root_var = f"v{lhs.idx}"
    else:
        clauses.append(f"(= __root {lhs.to_sexpr('v')})")
        root_var = "__root"

    for ev in extra_vars:
        clauses.append(f"(Active v{ev})")

    query = " ".join(clauses)
    rhs_sexpr = rhs.to_sexpr("v")
    return f"(rule ({query}) ((union {root_var} {rhs_sexpr})))"


def _compile_axiom_rules(eq: Equation) -> list[str]:
    """Compile an equation `lhs = rhs` into bidirectional egglog rules."""
    if eq.is_tautology():
        return []
    r1 = _emit_directional_rule(eq.lhs, eq.rhs)
    r2 = _emit_directional_rule(eq.rhs, eq.lhs)
    return [r1] if r1 == r2 else [r1, r2]


def _build_egglog_preamble(
    theory: Theory,
    target: Equation,
    bridge_terms: Sequence[Term] = (),
    derived_ops: Sequence[DerivedOperator] = (),
) -> str:
    lines: list[str] = [
        "(datatype Term (Var i64) (Op Term Term))",
        "(relation Active (Term))",
        # Propagate Active down subterms so rules can safely instantiate free/bare vars
        "(rule ((Active (Op a b))) ((Active a) (Active b)))",
        "(rule ((= t (Var n))) ((Active t)))",
    ]

    for dop in derived_ops:
        lines.append(dop.egglog_declaration())
        lines.extend(dop.egglog_definition_rules())

    for axiom in theory.axioms:
        lines.extend(_compile_axiom_rules(axiom))

    # Ground target LHS/RHS and mark them Active
    lines.append(f"(let $lhs {target.lhs.to_ground_sexpr()})")
    lines.append(f"(let $rhs {target.rhs.to_ground_sexpr()})")
    lines.append("(Active $lhs)")
    lines.append("(Active $rhs)")

    # Ensure at least one witness ground variable exists even for constant-only targets
    all_vars = sorted(target.var_set() | {0})
    for v in all_vars:
        lines.append(f"(Active (Var {v}))")

    # Inject optional bridge / cut-introduction terms proposed by search or a neural agent
    for idx, bterm in enumerate(bridge_terms):
        lines.append(f"(let $bridge_{idx} {bterm.to_ground_sexpr()})")
        lines.append(f"(Active $bridge_{idx})")

    return "\n".join(lines)


class EgglogProverBackend:
    """Equational prover backed by egglog-python (`egglog.bindings.EGraph`)."""

    name: str = "egglog-python"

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
    ) -> ProofResult:
        t0 = time.perf_counter()

        if target.is_tautology():
            return ProofResult(
                status=Status.PROVED,
                iterations=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.name,
                saturated=True,
            )

        egraph = eb.EGraph()
        preamble = _build_egglog_preamble(
            theory,
            target,
            bridge_terms=bridge_terms,
            derived_ops=derived_ops,
        )

        try:
            egraph.parse_and_run_program(preamble)
        except eb.EggSmolError as exc:
            return ProofResult(
                status=Status.UNKNOWN,
                iterations=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.name,
                error=str(exc),
            )

        # Quick check before any rewrite iterations (in case of syntactic identity)
        if self._check_equal(egraph):
            return self._finish(
                egraph,
                Status.PROVED,
                iterations=0,
                t0=t0,
                saturated=False,
                capture_egraph=capture_egraph,
            )

        cumulative_matches = 0
        saturated = False

        for step in range(1, max_iters + 1):
            try:
                outputs = egraph.parse_and_run_program("(run 1)")
            except eb.EggSmolError as exc:
                return ProofResult(
                    status=Status.UNKNOWN,
                    iterations=step,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    backend=self.name,
                    error=str(exc),
                )

            if self._check_equal(egraph):
                return self._finish(
                    egraph,
                    Status.PROVED,
                    iterations=step,
                    t0=t0,
                    saturated=False,
                    capture_egraph=capture_egraph,
                )

            updated = False
            step_matches = 0
            for out in outputs:
                report = getattr(out, "report", None)
                if report is not None:
                    updated = updated or bool(getattr(report, "updated", False))
                    matches_map = getattr(report, "num_matches_per_rule", {})
                    if isinstance(matches_map, dict):
                        step_matches += sum(matches_map.values())

            cumulative_matches += step_matches

            if not updated:
                saturated = True
                return self._finish(
                    egraph,
                    Status.UNKNOWN,
                    iterations=step,
                    t0=t0,
                    saturated=True,
                    capture_egraph=capture_egraph,
                )

            # Soft budget guard against exponential e-graph blowup on expanding axioms
            if cumulative_matches >= max_nodes:
                return self._finish(
                    egraph,
                    Status.UNKNOWN,
                    iterations=step,
                    t0=t0,
                    saturated=False,
                    capture_egraph=capture_egraph,
                )

        return self._finish(
            egraph,
            Status.UNKNOWN,
            iterations=max_iters,
            t0=t0,
            saturated=saturated,
            capture_egraph=capture_egraph,
        )

    @staticmethod
    def _check_equal(egraph: eb.EGraph) -> bool:
        try:
            egraph.parse_and_run_program("(check (= $lhs $rhs))")
            return True
        except eb.EggSmolError:
            return False

    def _finish(
        self,
        egraph: eb.EGraph,
        status: Status,
        *,
        iterations: int,
        t0: float,
        saturated: bool,
        capture_egraph: bool,
    ) -> ProofResult:
        nodes = 0
        eclasses = 0
        witness_json: str | None = None

        if capture_egraph:
            raw = egraph.serialize([]).to_json()
            witness_json = raw
            parsed = json.loads(raw)
            nodes = len(parsed.get("nodes", {}))
            eclasses = len({n["eclass"] for n in parsed.get("nodes", {}).values()})

        return ProofResult(
            status=status,
            iterations=iterations,
            egraph_nodes=nodes,
            egraph_classes=eclasses,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.name,
            saturated=saturated,
            witness_json=witness_json,
        )
