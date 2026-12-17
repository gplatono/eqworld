"""Heterogeneous directed graph / e-graph state representation (PyTorch-ready NumPy arrays).

Designed so neural models operate directly on canonical algebraic structure
with zero prose tokenization or arbitrary variable-name leakage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

from eqworld.core.types import Equation, Term, Theory, Var
from eqworld.library.concepts import ConceptLibrary


class NodeType(IntEnum):
    VAR = 0
    OP = 1
    AXIOM = 2
    GOAL = 3
    ECLASS = 4
    DERIVED_OP = 5
    WORKSPACE = 6  # Global latent register node for recurrent graph transformers


class EdgeType(IntEnum):
    LEFT_ARG = 0
    RIGHT_ARG = 1
    EQ_LHS = 2
    EQ_RHS = 3
    MEMBER_OF_ECLASS = 4
    DERIVED_DEF = 5
    WORKSPACE_LINK = 6


@dataclass(frozen=True, slots=True)
class GraphState:
    """Compact tensor-ready heterogeneous graph representation.

    - `node_types`: int64 array of shape `[N]` with `NodeType` IDs.
    - `node_values`: int64 array of shape `[N]` (e.g., canonical variable index, arity, or -1).
    - `edge_index`: int64 array of shape `[2, E]` (COO format: `[src, dst]`, PyG-compatible).
    - `edge_types`: int64 array of shape `[E]` with `EdgeType` IDs.
    """

    node_types: np.ndarray
    node_values: np.ndarray
    edge_index: np.ndarray
    edge_types: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return int(self.node_types.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "node_types": self.node_types.tolist(),
            "node_values": self.node_values.tolist(),
            "edge_index": self.edge_index.tolist(),
            "edge_types": self.edge_types.tolist(),
            "meta": self.meta,
        }


class _GraphBuilder:
    def __init__(self) -> None:
        self.node_types: list[int] = []
        self.node_values: list[int] = []
        self.src: list[int] = []
        self.dst: list[int] = []
        self.edge_types: list[int] = []
        # Structural hash-consing so identical subterms share one node in the DAG
        self._term_cache: dict[Term, int] = {}

    def add_node(self, ntype: NodeType, value: int = -1) -> int:
        nid = len(self.node_types)
        self.node_types.append(int(ntype))
        self.node_values.append(int(value))
        return nid

    def add_edge(self, u: int, v: int, etype: EdgeType) -> None:
        self.src.append(u)
        self.dst.append(v)
        self.edge_types.append(int(etype))

    def intern_term(self, term: Term) -> int:
        if term in self._term_cache:
            return self._term_cache[term]
        if isinstance(term, Var):
            nid = self.add_node(NodeType.VAR, value=term.idx)
        else:
            l_id = self.intern_term(term.left)
            r_id = self.intern_term(term.right)
            nid = self.add_node(NodeType.OP, value=term.ops())
            self.add_edge(nid, l_id, EdgeType.LEFT_ARG)
            self.add_edge(nid, r_id, EdgeType.RIGHT_ARG)
        self._term_cache[term] = nid
        return nid

    def build(self, meta: dict[str, Any] | None = None) -> GraphState:
        edge_index = (
            np.array([self.src, self.dst], dtype=np.int64)
            if self.src
            else np.zeros((2, 0), dtype=np.int64)
        )
        return GraphState(
            node_types=np.array(self.node_types, dtype=np.int64),
            node_values=np.array(self.node_values, dtype=np.int64),
            edge_index=edge_index,
            edge_types=np.array(self.edge_types, dtype=np.int64),
            meta=meta or {},
        )


def build_problem_graph(
    theory: Theory,
    target: Equation,
    *,
    library: ConceptLibrary | None = None,
    num_workspace_nodes: int = 2,
) -> GraphState:
    """Encode `(theory, target, library)` as a hash-consed heterogeneous DAG."""
    gb = _GraphBuilder()

    # Global latent workspace nodes (for Recurrent Graph Transformer registers)
    ws_ids = [gb.add_node(NodeType.WORKSPACE, value=i) for i in range(num_workspace_nodes)]

    for idx, ax in enumerate(theory.axioms):
        ax_id = gb.add_node(NodeType.AXIOM, value=idx)
        lhs_id = gb.intern_term(ax.lhs)
        rhs_id = gb.intern_term(ax.rhs)
        gb.add_edge(ax_id, lhs_id, EdgeType.EQ_LHS)
        gb.add_edge(ax_id, rhs_id, EdgeType.EQ_RHS)
        for ws in ws_ids:
            gb.add_edge(ws, ax_id, EdgeType.WORKSPACE_LINK)

    goal_id = gb.add_node(NodeType.GOAL, value=0)
    g_lhs = gb.intern_term(target.lhs)
    g_rhs = gb.intern_term(target.rhs)
    gb.add_edge(goal_id, g_lhs, EdgeType.EQ_LHS)
    gb.add_edge(goal_id, g_rhs, EdgeType.EQ_RHS)
    for ws in ws_ids:
        gb.add_edge(ws, goal_id, EdgeType.WORKSPACE_LINK)

    if library is not None:
        for dop in library.derived_ops:
            d_id = gb.add_node(NodeType.DERIVED_OP, value=dop.arity)
            body_id = gb.intern_term(dop.body)
            gb.add_edge(d_id, body_id, EdgeType.DERIVED_DEF)
            for ws in ws_ids:
                gb.add_edge(ws, d_id, EdgeType.WORKSPACE_LINK)

        for idx, lemma in enumerate(library.lemmas):
            l_id = gb.add_node(NodeType.AXIOM, value=1000 + idx)
            gb.add_edge(l_id, gb.intern_term(lemma.lhs), EdgeType.EQ_LHS)
            gb.add_edge(l_id, gb.intern_term(lemma.rhs), EdgeType.EQ_RHS)

    return gb.build(
        meta={
            "source": "problem_dag",
            "num_axioms": len(theory.axioms),
            "num_workspace_nodes": num_workspace_nodes,
        }
    )


def build_egraph_state(egglog_json: str, num_workspace_nodes: int = 2) -> GraphState:
    """Convert a live serialized `egglog` e-graph JSON into a heterogeneous hypergraph.

    Filters out internal helper tables (e.g. `Active`) and keeps `Term` e-classes
    plus `Op`/`Var`/derived-op e-nodes so a graph policy can inspect live saturation state.
    """
    raw = json.loads(egglog_json)
    nodes_dict: dict[str, dict[str, Any]] = raw.get("nodes", {})

    gb = _GraphBuilder()
    ws_ids = [gb.add_node(NodeType.WORKSPACE, value=i) for i in range(num_workspace_nodes)]

    eclass_to_id: dict[str, int] = {}
    enode_to_id: dict[str, int] = {}

    # First pass: create e-class and relevant e-node vertices
    for node_key, info in nodes_dict.items():
        op_name: str = info.get("op", "")
        if op_name in ("Active",) or op_name.startswith("i64"):
            continue
        eclass_key: str = info["eclass"]
        if eclass_key not in eclass_to_id:
            ec_id = gb.add_node(NodeType.ECLASS, value=len(eclass_to_id))
            eclass_to_id[eclass_key] = ec_id
            for ws in ws_ids:
                gb.add_edge(ws, ec_id, EdgeType.WORKSPACE_LINK)

        if op_name == "Op":
            nid = gb.add_node(NodeType.OP, value=-1)
        elif op_name == "Var":
            nid = gb.add_node(NodeType.VAR, value=-1)
        elif op_name.lstrip("-").isdigit():
            # Primitive i64 child literal inside Var(i)
            continue
        else:
            nid = gb.add_node(NodeType.DERIVED_OP, value=len(info.get("children", [])))

        enode_to_id[node_key] = nid
        gb.add_edge(nid, eclass_to_id[eclass_key], EdgeType.MEMBER_OF_ECLASS)

    # Second pass: wire positional child edges from e-nodes to child e-classes
    for node_key, nid in enode_to_id.items():
        info = nodes_dict[node_key]
        op_name = info.get("op", "")
        children: list[str] = info.get("children", [])
        if op_name == "Var" and children:
            child_info = nodes_dict.get(children[0], {})
            raw_val = child_info.get("op", "-1")
            if isinstance(raw_val, str) and raw_val.lstrip("-").isdigit():
                gb.node_values[nid] = int(raw_val)
            continue

        for idx, child_key in enumerate(children):
            child_info = nodes_dict.get(child_key)
            if not child_info:
                continue
            target_ec = eclass_to_id.get(child_info["eclass"])
            if target_ec is None:
                continue
            etype = EdgeType.LEFT_ARG if idx == 0 else EdgeType.RIGHT_ARG
            gb.add_edge(nid, target_ec, etype)

    return gb.build(
        meta={
            "source": "egglog_egraph",
            "num_eclasses": len(eclass_to_id),
            "num_enodes": len(enode_to_id),
        }
    )
