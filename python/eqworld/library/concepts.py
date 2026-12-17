"""First-class invented abstractions (derived operators, lemmas, invariant families)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from eqworld.core.types import Equation, Term, Theory


@dataclass(frozen=True, slots=True)
class DerivedOperator:
    """A new algebraic operator defined in terms of the base magma operation.

    Example: `phi(x0, x1) := (x0 ◇ x1) ◇ x0`.
    In Wake-Sleep cycles, derived operators act as new conceptual lenses over a theory.
    """

    name: str
    arity: int
    body: Term

    def __post_init__(self) -> None:
        used = self.body.var_set()
        if any(v < 0 or v >= self.arity for v in used):
            raise ValueError(
                f"DerivedOperator {self.name!r} of arity {self.arity} references out-of-range vars {used}"
            )

    def expand(self, *args: Term) -> Term:
        if len(args) != self.arity:
            raise ValueError(f"{self.name} expects {self.arity} args, got {len(args)}")
        return self.body.substitute({i: arg for i, arg in enumerate(args)})

    def egglog_declaration(self) -> str:
        arg_sorts = " ".join(["Term"] * self.arity)
        return f"(constructor {self.name} ({arg_sorts}) Term)"

    def egglog_definition_rules(self) -> list[str]:
        arg_vars = " ".join(f"v{i}" for i in range(self.arity))
        lhs = f"({self.name} {arg_vars})"
        rhs = self.body.to_sexpr("v")
        # Both folding (body -> derived op) and unfolding (derived op -> body)
        return [
            f"(rule ((= __r {rhs})) ((union __r {lhs})))",
            f"(rule ((= __r {lhs})) ((union __r {rhs})))",
        ]


# An InvariantEvaluator takes (theory, target) and returns a witness dict if refuted, else None.
InvariantEvaluator = Callable[[Theory, Equation], dict[str, Any] | None]


@dataclass(slots=True)
class InvariantFamily:
    """A reusable semantic separator (e.g., an algebraic homomorphism or structural hash)."""

    name: str
    description: str
    evaluator: InvariantEvaluator
    refutations_count: int = 0


@dataclass
class ConceptLibrary:
    """Mutable registry of invented abstractions tracked across Wake-Sleep cycles."""

    derived_ops: list[DerivedOperator] = field(default_factory=list)
    lemmas: list[Equation] = field(default_factory=list)
    invariant_families: list[InvariantFamily] = field(default_factory=list)

    def add_derived_op(self, op: DerivedOperator) -> None:
        if all(existing.name != op.name for existing in self.derived_ops):
            self.derived_ops.append(op)

    def add_lemma(self, eq: Equation) -> None:
        if eq not in self.lemmas:
            self.lemmas.append(eq)

    def add_invariant_family(self, family: InvariantFamily) -> None:
        if all(existing.name != family.name for existing in self.invariant_families):
            self.invariant_families.append(family)

    def summary(self) -> dict[str, int]:
        return {
            "derived_ops": len(self.derived_ops),
            "lemmas": len(self.lemmas),
            "invariant_families": len(self.invariant_families),
        }
