"""Canonicalization, parsing, and enumeration of magma terms and equational laws."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

from eqworld.core.types import Equation, Op, Term, Var


def _rename_term(term: Term, mapping: dict[int, int]) -> Term:
    if isinstance(term, Var):
        if term.idx not in mapping:
            mapping[term.idx] = len(mapping)
        return Var(mapping[term.idx])
    return Op(_rename_term(term.left, mapping), _rename_term(term.right, mapping))


def canonicalize_term(term: Term) -> Term:
    """Rename variables in left-to-right first-occurrence order (0, 1, 2, ...)."""
    return _rename_term(term, {})


def _term_sort_key(term: Term) -> tuple:
    """Total structural ordering over canonical terms (size first, then structure)."""
    if isinstance(term, Var):
        return (0, term.idx)
    return (1, term.ops(), _term_sort_key(term.left), _term_sort_key(term.right))


def canonicalize_equation(eq: Equation) -> Equation:
    """Canonicalize an equation up to variable renaming and LHS/RHS symmetry."""
    m1: dict[int, int] = {}
    e1 = Equation(_rename_term(eq.lhs, m1), _rename_term(eq.rhs, m1))

    m2: dict[int, int] = {}
    e2 = Equation(_rename_term(eq.rhs, m2), _rename_term(eq.lhs, m2))

    k1 = (_term_sort_key(e1.lhs), _term_sort_key(e1.rhs))
    k2 = (_term_sort_key(e2.lhs), _term_sort_key(e2.rhs))
    return e1 if k1 <= k2 else e2


def dual_term(term: Term) -> Term:
    """Left-right mirror dual: swaps arguments of every binary Op."""
    if isinstance(term, Var):
        return term
    return Op(dual_term(term.right), dual_term(term.left))


def dual_equation(eq: Equation) -> Equation:
    """Left-right mirror dual of an equation, canonicalized."""
    return canonicalize_equation(Equation(dual_term(eq.lhs), dual_term(eq.rhs)))


# --- Minimal recursive-descent parser for readable equations ---


class _TokenStream:
    def __init__(self, text: str) -> None:
        self.tokens = self._tokenize(text)
        self.pos = 0

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        tokens: list[str] = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch.isspace():
                i += 1
            elif ch in "()=*◇·.":
                tokens.append("*" if ch in "*◇·." else ch)
                i += 1
            elif ch.isalnum() or ch == "_":
                j = i + 1
                while j < n and (text[j].isalnum() or text[j] == "_"):
                    j += 1
                tokens.append(text[i:j])
                i = j
            else:
                raise ValueError(f"Unexpected character {ch!r} at position {i} in {text!r}")
        return tokens

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def pop(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok


def _parse_expr(stream: _TokenStream, var_map: dict[str, int]) -> Term:
    left = _parse_atom(stream, var_map)
    while stream.peek() == "*":
        stream.pop()
        right = _parse_atom(stream, var_map)
        left = Op(left, right)
    return left


def _parse_atom(stream: _TokenStream, var_map: dict[str, int]) -> Term:
    tok = stream.peek()
    if tok is None:
        raise ValueError("Unexpected end of expression")
    if tok == "(":
        stream.pop()
        inner = _parse_expr(stream, var_map)
        if stream.pop() != ")":
            raise ValueError("Expected closing ')'")
        return inner
    if tok in (")", "*", "="):
        raise ValueError(f"Unexpected token {tok!r}")
    stream.pop()
    if tok not in var_map:
        var_map[tok] = len(var_map)
    return Var(var_map[tok])


def parse_term(text: str, canonical: bool = False) -> Term:
    """Parse a magma term such as 'x * (y * z)' or 'x0 ◇ x1'."""
    stream = _TokenStream(text)
    term = _parse_expr(stream, {})
    if stream.peek() is not None:
        raise ValueError(f"Trailing tokens in term: {stream.tokens[stream.pos:]}")
    return canonicalize_term(term) if canonical else term


def parse_equation(text: str, canonical: bool = True) -> Equation:
    """Parse an equation like 'x * (y * z) = (x * y) * z'."""
    if "=" not in text:
        raise ValueError(f"Equation must contain '=': {text!r}")
    lhs_s, rhs_s = text.split("=", 1)
    var_map: dict[str, int] = {}
    s_lhs = _TokenStream(lhs_s)
    lhs = _parse_expr(s_lhs, var_map)
    if s_lhs.peek() is not None:
        raise ValueError(f"Trailing tokens in LHS: {s_lhs.tokens[s_lhs.pos:]}")
    s_rhs = _TokenStream(rhs_s)
    rhs = _parse_expr(s_rhs, var_map)
    if s_rhs.peek() is not None:
        raise ValueError(f"Trailing tokens in RHS: {s_rhs.tokens[s_rhs.pos:]}")
    eq = Equation(lhs, rhs)
    return canonicalize_equation(eq) if canonical else eq


# --- Systematic enumeration of magma shapes & canonical laws ---


@lru_cache(maxsize=64)
def _binary_tree_shapes(num_ops: int) -> tuple[tuple, ...]:
    """Generate all full binary tree shapes with exactly `num_ops` internal nodes.

    Leaves are represented as `None`; internal nodes as `(left_shape, right_shape)`.
    """
    if num_ops == 0:
        return (None,)
    shapes: list[tuple] = []
    for left_ops in range(num_ops):
        right_ops = num_ops - 1 - left_ops
        for l_shape in _binary_tree_shapes(left_ops):
            for r_shape in _binary_tree_shapes(right_ops):
                shapes.append((l_shape, r_shape))
    return tuple(shapes)


def _fill_shape(shape: tuple | None, leaves: list[int], cursor: list[int]) -> Term:
    if shape is None:
        idx = leaves[cursor[0]]
        cursor[0] += 1
        return Var(idx)
    left = _fill_shape(shape[0], leaves, cursor)
    right = _fill_shape(shape[1], leaves, cursor)
    return Op(left, right)


def _restricted_growth_strings(length: int, max_vars: int) -> Iterator[list[int]]:
    """Yield all canonical variable labelings of `length` leaves using at most `max_vars` vars."""
    buf = [0] * length

    def backtrack(pos: int, next_var: int) -> Iterator[list[int]]:
        if pos == length:
            yield buf.copy()
            return
        limit = min(next_var + 1, max_vars)
        for v in range(limit):
            buf[pos] = v
            yield from backtrack(pos + 1, max(next_var, v + 1))

    if length == 0:
        return
    yield from backtrack(0, 0)


def enumerate_terms(max_ops: int, max_vars: int | None = None) -> list[Term]:
    """Enumerate all canonical magma terms with at most `max_ops` binary operations."""
    terms: list[Term] = []
    for ops in range(max_ops + 1):
        leaves = ops + 1
        v_cap = leaves if max_vars is None else min(leaves, max_vars)
        for shape in _binary_tree_shapes(ops):
            for labeling in _restricted_growth_strings(leaves, v_cap):
                terms.append(_fill_shape(shape, labeling, [0]))
    return terms


def enumerate_canonical_laws(
    max_ops: int,
    max_vars: int | None = None,
    deduplicate_dual: bool = False,
) -> list[Equation]:
    """Enumerate all distinct non-tautological magma laws with total ops <= `max_ops`."""
    seen: set[Equation] = set()
    laws: list[Equation] = []

    for total_ops in range(max_ops + 1):
        for lhs_ops in range(total_ops + 1):
            rhs_ops = total_ops - lhs_ops
            if lhs_ops > rhs_ops:
                # Symmetry of '=' makes lhs_ops <= rhs_ops sufficient.
                continue
            total_leaves = lhs_ops + rhs_ops + 2
            v_cap = total_leaves if max_vars is None else min(total_leaves, max_vars)
            lhs_shapes = _binary_tree_shapes(lhs_ops)
            rhs_shapes = _binary_tree_shapes(rhs_ops)
            for l_shape in lhs_shapes:
                for r_shape in rhs_shapes:
                    for labeling in _restricted_growth_strings(total_leaves, v_cap):
                        cursor = [0]
                        lhs = _fill_shape(l_shape, labeling, cursor)
                        rhs = _fill_shape(r_shape, labeling, cursor)
                        if lhs == rhs:
                            continue
                        eq = canonicalize_equation(Equation(lhs, rhs))
                        if eq in seen:
                            continue
                        if deduplicate_dual and dual_equation(eq) in seen:
                            continue
                        seen.add(eq)
                        laws.append(eq)

    return laws


FAMOUS_MAGMA_LAWS: dict[str, Equation] = {
    "singleton": parse_equation("x = y"),
    "idempotent": parse_equation("x = x * x"),
    "left_projection": parse_equation("x * y = x"),
    "right_projection": parse_equation("x * y = y"),
    "constant": parse_equation("x * y = z * w"),
    "left_constant": parse_equation("x * y = x * z"),
    "right_constant": parse_equation("x * y = z * y"),
    "commutative": parse_equation("x * y = y * x"),
    "associative": parse_equation("x * (y * z) = (x * y) * z"),
    "left_absorptive": parse_equation("x = x * (y * x)"),
    "involutive_square": parse_equation("x = (x * x) * (x * x)"),
    "left_involutive": parse_equation("x = y * (y * x)"),
    "right_involutive": parse_equation("x = (x * y) * y"),
    "central_groupoid": parse_equation("(x * y) * (y * z) = y"),
    "medial": parse_equation("(x * y) * (z * w) = (x * z) * (y * w)"),
    "left_self_distributive": parse_equation("x * (y * z) = (x * y) * (x * z)"),
    "right_self_distributive": parse_equation("(x * y) * z = (x * z) * (y * z)"),
    "stein_3": parse_equation("x * (x * y) = y * x"),
    "tarski_group_like": parse_equation("x = y * ((x * z) * (y * z))"),
    "eq1689": parse_equation("x = (y * x) * ((x * z) * z)"),
}
