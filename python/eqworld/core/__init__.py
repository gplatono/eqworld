"""Core domain primitives for eqworld (canonical terms, equations, and result types)."""

from eqworld.core.protocols import ProverBackend, RefuterBackend
from eqworld.core.terms import (
    FAMOUS_MAGMA_LAWS,
    canonicalize_equation,
    canonicalize_term,
    enumerate_canonical_laws,
    enumerate_terms,
    parse_equation,
    parse_term,
)
from eqworld.core.types import (
    Equation,
    Op,
    ProofResult,
    QueryResult,
    RefutationResult,
    Status,
    Term,
    Theory,
    Var,
)

__all__ = [
    "FAMOUS_MAGMA_LAWS",
    "Equation",
    "Op",
    "ProofResult",
    "ProverBackend",
    "QueryResult",
    "RefutationResult",
    "RefuterBackend",
    "Status",
    "Term",
    "Theory",
    "Var",
    "canonicalize_equation",
    "canonicalize_term",
    "enumerate_canonical_laws",
    "enumerate_terms",
    "parse_equation",
    "parse_term",
]
