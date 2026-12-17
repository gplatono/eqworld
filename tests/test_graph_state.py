"""Tests for non-language heterogeneous GraphState builders."""

import numpy as np

from eqworld.core.terms import FAMOUS_MAGMA_LAWS, parse_equation, parse_term
from eqworld.core.types import Status, Theory
from eqworld.engine import WorldEngine
from eqworld.graph.state import NodeType
from eqworld.library.concepts import DerivedOperator


def test_problem_graph_is_alpha_invariant_and_hash_consed() -> None:
    engine = WorldEngine()
    t1 = Theory.from_law(parse_equation("a * b = b * a"))
    g1 = parse_equation("u * (v * w) = (w * v) * u")

    t2 = Theory.from_law(parse_equation("x * y = y * x"))
    g2 = parse_equation("p * (q * r) = (r * q) * p")

    gs1 = engine.encode_problem_graph(t1, g1)
    gs2 = engine.encode_problem_graph(t2, g2)

    assert np.array_equal(gs1.node_types, gs2.node_types)
    assert np.array_equal(gs1.node_values, gs2.node_values)
    assert np.array_equal(gs1.edge_index, gs2.edge_index)
    assert np.array_equal(gs1.edge_types, gs2.edge_types)
    assert int(np.sum(gs1.node_types == NodeType.WORKSPACE)) == 2


def test_problem_graph_includes_library_derived_ops() -> None:
    engine = WorldEngine()
    engine.add_derived_op(DerivedOperator(name="conj", arity=2, body=parse_term("(x * y) * x")))
    gs = engine.encode_problem_graph(
        Theory.from_law(FAMOUS_MAGMA_LAWS["commutative"]),
        FAMOUS_MAGMA_LAWS["associative"],
    )
    assert int(np.sum(gs.node_types == NodeType.DERIVED_OP)) == 1


def test_egraph_state_export_from_live_egglog_proof() -> None:
    engine = WorldEngine()
    theory = Theory.from_law(FAMOUS_MAGMA_LAWS["commutative"])
    target = parse_equation("x * (y * z) = (z * y) * x")
    proof = engine.prove(theory, target, max_iters=4, capture_egraph=True)
    assert proof.status == Status.PROVED

    egs = engine.encode_egraph(proof)
    assert egs.num_nodes > 0
    assert egs.num_edges > 0
    assert int(np.sum(egs.node_types == NodeType.ECLASS)) >= 1
    assert egs.meta["source"] == "egglog_egraph"
