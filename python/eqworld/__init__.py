"""eqworld: Equational & Invariant Discovery World."""

from eqworld.benchmark import BenchmarkSummary, run_implication_benchmark
from eqworld.core import (
    FAMOUS_MAGMA_LAWS,
    Equation,
    Op,
    ProofResult,
    QueryResult,
    RefutationResult,
    Status,
    Term,
    Theory,
    Var,
    canonicalize_equation,
    enumerate_canonical_laws,
    parse_equation,
    parse_term,
)
from eqworld.engine import WorldEngine
from eqworld.graph import EdgeType, GraphState, NodeType
from eqworld.library import ConceptLibrary, DerivedOperator, InvariantFamily

__version__ = "0.1.0"

__all__ = [
    "FAMOUS_MAGMA_LAWS",
    "BenchmarkSummary",
    "ConceptLibrary",
    "DerivedOperator",
    "EdgeType",
    "Equation",
    "GraphState",
    "InvariantFamily",
    "NodeType",
    "Op",
    "ProofResult",
    "QueryResult",
    "RefutationResult",
    "Status",
    "Term",
    "Theory",
    "Var",
    "WorldEngine",
    "__version__",
    "canonicalize_equation",
    "enumerate_canonical_laws",
    "parse_equation",
    "parse_term",
    "run_implication_benchmark",
]
