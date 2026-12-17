"""Tests for EgglogProverBackend (equational saturation, edge cases, derived ops)."""

from eqworld.backends.egglog_prover import EgglogProverBackend
from eqworld.core.terms import FAMOUS_MAGMA_LAWS, parse_equation, parse_term
from eqworld.core.types import Status, Theory
from eqworld.library.concepts import DerivedOperator


def test_proves_tautology_zero_iters() -> None:
    prover = EgglogProverBackend()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["commutative"])
    res = prover.prove(theory, parse_equation("x * y = x * y", canonical=False))
    assert res.status == Status.PROVED
    assert res.iterations == 0


def test_proves_commutativity_nested_and_captures_egraph() -> None:
    prover = EgglogProverBackend()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["commutative"])
    target = parse_equation("x * (y * z) = (z * y) * x")
    res = prover.prove(theory, target, max_iters=5, capture_egraph=True)
    assert res.status == Status.PROVED
    assert res.witness_json is not None
    assert res.egraph_nodes > 0
    assert res.egraph_classes > 0


def test_proves_singleton_implies_everything() -> None:
    prover = EgglogProverBackend()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["singleton"])
    res = prover.prove(theory, FAMOUS_MAGMA_LAWS["associative"], max_iters=3)
    assert res.status == Status.PROVED


def test_proves_left_projection_implies_associativity_and_idempotence() -> None:
    prover = EgglogProverBackend()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["left_projection"])
    assert prover.prove(theory, FAMOUS_MAGMA_LAWS["associative"]).status == Status.PROVED
    assert prover.prove(theory, FAMOUS_MAGMA_LAWS["idempotent"]).status == Status.PROVED


def test_proves_constant_implies_associativity_and_commutativity() -> None:
    prover = EgglogProverBackend()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["constant"])
    assert prover.prove(theory, FAMOUS_MAGMA_LAWS["associative"]).status == Status.PROVED
    assert prover.prove(theory, FAMOUS_MAGMA_LAWS["commutative"]).status == Status.PROVED


def test_does_not_falsely_prove_commutativity_implies_associativity() -> None:
    prover = EgglogProverBackend()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["commutative"])
    res = prover.prove(theory, FAMOUS_MAGMA_LAWS["associative"], max_iters=4)
    assert res.status == Status.UNKNOWN


def test_derived_operator_and_bridge_terms_integrate_cleanly() -> None:
    prover = EgglogProverBackend()
    dop = DerivedOperator(name="sq", arity=1, body=parse_term("x * x"))
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["idempotent"])
    target = parse_equation("x = (x * x) * (x * x)")
    res = prover.prove(
        theory,
        target,
        max_iters=4,
        bridge_terms=(parse_term("x * x"),),
        derived_ops=(dop,),
    )
    assert res.status == Status.PROVED
