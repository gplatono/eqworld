"""Tests for ModelRefuterBackend (symbolic infinite, affine Z/mZ, Cayley, custom invariants)."""

from eqworld.backends.model_refuter import ModelRefuterBackend
from eqworld.core.terms import FAMOUS_MAGMA_LAWS, parse_equation
from eqworld.core.types import Status, Theory
from eqworld.library.concepts import InvariantFamily


def test_refutes_commutativity_implies_associativity() -> None:
    refuter = ModelRefuterBackend()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["commutative"])
    res = refuter.refute(theory, FAMOUS_MAGMA_LAWS["associative"])
    assert res.status == Status.REFUTED
    assert res.witness


def test_refutes_associativity_implies_commutativity() -> None:
    refuter = ModelRefuterBackend()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["associative"])
    res = refuter.refute(theory, FAMOUS_MAGMA_LAWS["commutative"])
    assert res.status == Status.REFUTED


def test_refutes_idempotent_implies_associative_via_affine_or_cayley() -> None:
    refuter = ModelRefuterBackend()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["idempotent"])
    res = refuter.refute(theory, FAMOUS_MAGMA_LAWS["associative"])
    assert res.status == Status.REFUTED


def test_refutes_central_groupoid_implies_idempotent_via_size4_table() -> None:
    refuter = ModelRefuterBackend()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["central_groupoid"])
    res = refuter.refute(theory, FAMOUS_MAGMA_LAWS["idempotent"])
    assert res.status == Status.REFUTED


def test_does_not_refute_valid_implication() -> None:
    refuter = ModelRefuterBackend()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["left_projection"])
    res = refuter.refute(theory, FAMOUS_MAGMA_LAWS["associative"])
    assert res.status == Status.UNKNOWN


def test_custom_invariant_family_plugin() -> None:
    refuter = ModelRefuterBackend()

    def var_count_separator(theory: Theory, target) -> dict | None:
        # Separates using free semilattice size if theory preserves var-set and target does not
        if (
            all(ax.lhs.var_set() == ax.rhs.var_set() for ax in theory.axioms)
            and target.lhs.var_set() != target.rhs.var_set()
        ):
            return {"reason": "var_set_mismatch"}
        return None

    fam = InvariantFamily(
        name="var_set_sep",
        description="Free semilattice variable-set separator",
        evaluator=var_count_separator,
    )
    res = refuter.refute(
        Theory.from_law(FAMOUS_MAGMA_LAWS["commutative"]),
        parse_equation("x * y = x"),
        extra_invariants=(fam,),
    )
    assert res.status == Status.REFUTED
    assert res.model_kind == "invariant:var_set_sep"
    assert fam.refutations_count == 1
