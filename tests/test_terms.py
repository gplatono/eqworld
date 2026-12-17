"""Tests for canonical magma terms, parsing, and enumeration."""

from eqworld.core.terms import (
    canonicalize_equation,
    dual_equation,
    enumerate_canonical_laws,
    parse_equation,
)
from eqworld.core.types import Op, Var


def test_parse_and_canonicalize_symmetry_and_renaming() -> None:
    e1 = parse_equation("a * b = b * a")
    e2 = parse_equation("y ◇ x = x ◇ y")
    assert e1 == e2
    assert e1.lhs == Op(Var(0), Var(1))
    assert e1.rhs == Op(Var(1), Var(0))


def test_canonicalize_orders_smaller_side_first() -> None:
    e1 = parse_equation("(x * y) * z = x")
    e2 = parse_equation("a = (a * b) * c")
    assert e1 == e2
    assert isinstance(e1.lhs, Var)


def test_dual_equation_swaps_projections() -> None:
    left_proj = parse_equation("x * y = x")
    right_proj = parse_equation("x * y = y")
    assert dual_equation(left_proj) == right_proj
    assert dual_equation(right_proj) == left_proj


def test_enumerate_canonical_laws_deduplicated() -> None:
    laws_ops2 = enumerate_canonical_laws(max_ops=2)
    assert len(laws_ops2) == len(set(laws_ops2))
    assert all(not eq.is_tautology() for eq in laws_ops2)
    assert all(canonicalize_equation(eq) == eq for eq in laws_ops2)
    # Must contain singleton, idempotence, left/right projection, commutativity, constant
    for expected in ("x = y", "x = x * x", "x * y = x", "x * y = y", "x * y = y * x"):
        assert parse_equation(expected) in laws_ops2
