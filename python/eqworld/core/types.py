"""Immutable domain types mirrored 1-to-1 by crates/eqworld-core."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


@dataclass(frozen=True, slots=True, order=True)
class Var:
    """Canonical variable node (0-indexed, language-free)."""

    idx: int

    def ops(self) -> int:
        return 0

    def size(self) -> int:
        return 1

    def depth(self) -> int:
        return 0

    def vars_ordered(self) -> tuple[int, ...]:
        return (self.idx,)

    def var_set(self) -> frozenset[int]:
        return frozenset((self.idx,))

    def substitute(self, mapping: dict[int, Term]) -> Term:
        return mapping.get(self.idx, self)

    def to_sexpr(self, var_prefix: str = "v") -> str:
        return f"{var_prefix}{self.idx}"

    def to_ground_sexpr(self) -> str:
        return f"(Var {self.idx})"

    def pretty(self, op_sym: str = "◇") -> str:
        return f"x{self.idx}"

    def __str__(self) -> str:
        return self.pretty()


@dataclass(frozen=True, slots=True, order=True)
class Op:
    """Binary magma operation node."""

    left: Term
    right: Term

    def ops(self) -> int:
        return 1 + self.left.ops() + self.right.ops()

    def size(self) -> int:
        return 1 + self.left.size() + self.right.size()

    def depth(self) -> int:
        return 1 + max(self.left.depth(), self.right.depth())

    def vars_ordered(self) -> tuple[int, ...]:
        seen: list[int] = []
        for v in (*self.left.vars_ordered(), *self.right.vars_ordered()):
            if v not in seen:
                seen.append(v)
        return tuple(seen)

    def var_set(self) -> frozenset[int]:
        return self.left.var_set() | self.right.var_set()

    def substitute(self, mapping: dict[int, Term]) -> Term:
        return Op(self.left.substitute(mapping), self.right.substitute(mapping))

    def to_sexpr(self, var_prefix: str = "v") -> str:
        return f"(Op {self.left.to_sexpr(var_prefix)} {self.right.to_sexpr(var_prefix)})"

    def to_ground_sexpr(self) -> str:
        return f"(Op {self.left.to_ground_sexpr()} {self.right.to_ground_sexpr()})"

    def pretty(self, op_sym: str = "◇") -> str:
        l_str = self.left.pretty(op_sym)
        r_str = self.right.pretty(op_sym)
        if isinstance(self.left, Op):
            l_str = f"({l_str})"
        if isinstance(self.right, Op):
            r_str = f"({r_str})"
        return f"{l_str} {op_sym} {r_str}"

    def __str__(self) -> str:
        return self.pretty()


Term = Var | Op


@dataclass(frozen=True, slots=True)
class Equation:
    """Universally quantified equational law: lhs = rhs."""

    lhs: Term
    rhs: Term

    def ops(self) -> int:
        return self.lhs.ops() + self.rhs.ops()

    def var_set(self) -> frozenset[int]:
        return self.lhs.var_set() | self.rhs.var_set()

    def vars_ordered(self) -> tuple[int, ...]:
        seen: list[int] = []
        for v in (*self.lhs.vars_ordered(), *self.rhs.vars_ordered()):
            if v not in seen:
                seen.append(v)
        return tuple(seen)

    def is_tautology(self) -> bool:
        return self.lhs == self.rhs

    def flipped(self) -> Equation:
        return Equation(self.rhs, self.lhs)

    def pretty(self, op_sym: str = "◇") -> str:
        return f"{self.lhs.pretty(op_sym)} = {self.rhs.pretty(op_sym)}"

    def __str__(self) -> str:
        return self.pretty()


@dataclass(frozen=True, slots=True)
class Theory:
    """Finite equational theory (set of universally quantified axioms)."""

    axioms: tuple[Equation, ...]
    name: str = ""

    @classmethod
    def from_law(cls, eq: Equation, name: str = "") -> Theory:
        return cls(axioms=(eq,), name=name)

    def var_count(self) -> int:
        if not self.axioms:
            return 0
        return max((max(eq.var_set(), default=-1) for eq in self.axioms), default=-1) + 1


class Status(str, Enum):
    PROVED = "proved"
    REFUTED = "refuted"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ProofResult:
    """Result from a formal equational prover backend."""

    status: Status
    iterations: int
    egraph_nodes: int = 0
    egraph_classes: int = 0
    elapsed_ms: float = 0.0
    backend: str = "egglog-python"
    saturated: bool = False
    witness_json: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class RefutationResult:
    """Result from a semantic model / invariant refuter backend."""

    status: Status
    model_kind: str = ""
    witness: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    backend: str = "python-refuter"


@dataclass(frozen=True, slots=True)
class QueryResult:
    """Combined outcome from WorldEngine.query(theory, target)."""

    status: Status
    proof: ProofResult | None = None
    refutation: RefutationResult | None = None
    elapsed_ms: float = 0.0
