"""Multi-layer algebraic model & invariant refuter backend.

Refutes non-implications `T ⊬ e` by finding a sound magma model M with M ⊨ T and M ⊭ e:
1. Exact infinite symbolic models (free semigroup, free commutative semigroup,
   free semilattice, and linear/affine magmas over Z).
2. Exact O(|t|) symbolic affine models over Z/mZ (x ◇ y = a*x + b*y + c mod m).
3. Fast finite Cayley-table library (all 16 size-2 magmas + curated size-3/4 algebras)
   and optional randomized finite search for remaining cases.
4. Pluggable AI-discovered `InvariantFamily` evaluators from `ConceptLibrary`.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from eqworld.core.types import Equation, RefutationResult, Status, Term, Theory, Var

if TYPE_CHECKING:
    from eqworld.library.concepts import InvariantFamily


# --- Layer 1: Exact Infinite Symbolic Magma Models ---


def _eval_free_semigroup(term: Term) -> tuple[int, ...]:
    """Free semigroup (ordered tuple of leaves): x ◇ y = concat(x, y)."""
    if isinstance(term, Var):
        return (term.idx,)
    return _eval_free_semigroup(term.left) + _eval_free_semigroup(term.right)


def _eval_free_comm_semigroup(term: Term) -> dict[int, int]:
    """Free commutative semigroup (variable multiplicity map): x ◇ y = x + y."""
    if isinstance(term, Var):
        return {term.idx: 1}
    left = _eval_free_comm_semigroup(term.left)
    right = _eval_free_comm_semigroup(term.right)
    out = dict(left)
    for k, v in right.items():
        out[k] = out.get(k, 0) + v
    return out


def _eval_free_semilattice(term: Term) -> frozenset[int]:
    """Free semilattice (set of variables): x ◇ y = x ∪ y."""
    return term.var_set()


def _eval_linear_coeffs(
    term: Term,
    a: int,
    b: int,
    c: int,
    modulus: int | None,
) -> tuple[int, dict[int, int]]:
    """Symbolically evaluate term under x ◇ y = a*x + b*y + c (over Z or Z/mZ).

    Returns (constant_term, {var_idx: coeff}) with zero coefficients pruned.
    Two terms are equal for ALL inputs in Z (or Z/mZ) iff their canonical
    (constant_term, coeff_dict) pairs are identical.
    """
    if isinstance(term, Var):
        c_val = 1 % modulus if modulus is not None else 1
        return (0, {term.idx: c_val} if c_val != 0 else {})

    c_l, w_l = _eval_linear_coeffs(term.left, a, b, c, modulus)
    c_r, w_r = _eval_linear_coeffs(term.right, a, b, c, modulus)

    const = a * c_l + b * c_r + c
    if modulus is not None:
        const %= modulus

    weights: dict[int, int] = {}
    for k in set(w_l) | set(w_r):
        val = a * w_l.get(k, 0) + b * w_r.get(k, 0)
        if modulus is not None:
            val %= modulus
        if val != 0:
            weights[k] = val
    return const, weights


def _holds_symbolic(eq: Equation, eval_fn: Any) -> bool:
    return eval_fn(eq.lhs) == eval_fn(eq.rhs)


# Small rich set of integer affine magmas (a, b, c) over Z (infinite models)
_INFINITE_LINEAR_PARAMS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 1),   # left successor: x ◇ y = x + 1
    (0, 1, 1),   # right successor: x ◇ y = y + 1
    (1, 1, 1),   # shifted addition: x ◇ y = x + y + 1
    (1, -1, 0),  # subtraction: x ◇ y = x - y
    (-1, 1, 0),  # reverse subtraction: x ◇ y = y - x
    (-1, -1, 0), # negated sum: x ◇ y = -x - y
    (2, -1, 0),  # affine reflection (idempotent + medial): 2x - y
    (-1, 2, 0),  # dual affine reflection: 2y - x
    (2, 1, 0),   # asymmetric linear: 2x + y
    (1, 2, 0),   # dual asymmetric linear: x + 2y
    (0, -1, 0),  # right negation: -y
    (-1, 0, 0),  # left negation: -x
    (0, -1, 1),  # 1 - y
    (-1, 0, 1),  # 1 - x
)


# --- Layer 3: Fast Finite Cayley-Table Models (Vectorized NumPy) ---


def _all_size2_tables() -> list[tuple[str, np.ndarray]]:
    tables: list[tuple[str, np.ndarray]] = []
    for mask in range(16):
        arr = np.array(
            [
                [(mask >> 0) & 1, (mask >> 1) & 1],
                [(mask >> 2) & 1, (mask >> 3) & 1],
            ],
            dtype=np.int16,
        )
        tables.append((f"size2_mask{mask}", arr))
    return tables


def _curated_small_tables() -> list[tuple[str, np.ndarray]]:
    """Curated non-affine finite magmas of size 3 and 4 (quasigroups, bands, central, etc.)."""
    tables = _all_size2_tables()

    # Size-3 rock-paper-scissors (commutative, idempotent, non-associative)
    tables.append(
        (
            "size3_rps",
            np.array([[0, 1, 0], [1, 1, 2], [0, 2, 2]], dtype=np.int16),
        )
    )
    # Size-3 non-commutative band / semilattice-like
    tables.append(
        (
            "size3_skew_band",
            np.array([[0, 0, 0], [1, 1, 0], [2, 0, 2]], dtype=np.int16),
        )
    )
    # Size-3 non-associative Latin square (quasigroup)
    tables.append(
        (
            "size3_quasigroup_nonassoc",
            np.array([[0, 2, 1], [1, 0, 2], [2, 1, 0]], dtype=np.int16),
        )
    )
    # Size-3 nilpotent / zero-absorbing
    tables.append(
        (
            "size3_nilpotent",
            np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=np.int16),
        )
    )
    # Size-3 cyclic shift on left / absorbing 0
    tables.append(
        (
            "size3_shift_abs",
            np.array([[0, 0, 0], [0, 2, 1], [0, 1, 2]], dtype=np.int16),
        )
    )
    # Size-4 central groupoid: (a, b) ◇ (c, d) = (b, c) on Z2 x Z2
    cg = np.zeros((4, 4), dtype=np.int16)
    for x in range(4):
        for y in range(4):
            a, b = divmod(x, 2)
            c, d = divmod(y, 2)
            cg[x, y] = b * 2 + c
    tables.append(("size4_central_groupoid", cg))

    # Size-4 Klein four-group (associative, commutative, involutive)
    tables.append(
        (
            "size4_klein4",
            np.array(
                [
                    [0, 1, 2, 3],
                    [1, 0, 3, 2],
                    [2, 3, 0, 1],
                    [3, 2, 1, 0],
                ],
                dtype=np.int16,
            ),
        )
    )
    # Size-4 left-zero x right-zero rectangular band: (a, b) ◇ (c, d) = (a, d)
    rb = np.zeros((4, 4), dtype=np.int16)
    for x in range(4):
        for y in range(4):
            a, _ = divmod(x, 2)
            _, d = divmod(y, 2)
            rb[x, y] = a * 2 + d
    tables.append(("size4_rect_band", rb))

    return tables


_CURATED_TABLES: list[tuple[str, np.ndarray]] = _curated_small_tables()


def _eval_term_table(term: Term, table: np.ndarray, env: dict[int, np.ndarray]) -> np.ndarray:
    if isinstance(term, Var):
        return env[term.idx]
    l_val = _eval_term_table(term.left, table, env)
    r_val = _eval_term_table(term.right, table, env)
    return table[l_val, r_val]


def _equation_holds_on_table(eq: Equation, table: np.ndarray) -> bool:
    """Check whether `eq` holds universally on finite magma `table` (size n x n)."""
    n = table.shape[0]
    vs = sorted(eq.var_set())
    if not vs:
        return True
    k = len(vs)
    # Build vectorized assignment grid of shape (n**k,) per variable
    grids = np.indices((n,) * k, dtype=np.int16).reshape(k, -1)
    env = {v: grids[i] for i, v in enumerate(vs)}
    lhs_vals = _eval_term_table(eq.lhs, table, env)
    rhs_vals = _eval_term_table(eq.rhs, table, env)
    return bool(np.array_equal(lhs_vals, rhs_vals))


def _theory_refuted_by_table(theory: Theory, target: Equation, table: np.ndarray) -> bool:
    # Check target first (usually fails immediately on most random tables)
    if _equation_holds_on_table(target, table):
        return False
    return all(_equation_holds_on_table(ax, table) for ax in theory.axioms)


class ModelRefuterBackend:
    """Layered algebraic model & invariant refuter."""

    name: str = "python-refuter"

    def __init__(self, random_trials: int = 128, seed: int = 42) -> None:
        self.random_trials = random_trials
        self.seed = seed

    def refute(
        self,
        theory: Theory,
        target: Equation,
        *,
        max_domain_size: int = 4,
        max_modulus: int = 7,
        extra_invariants: Sequence[InvariantFamily] = (),
    ) -> RefutationResult:
        t0 = time.perf_counter()

        if target.is_tautology():
            return RefutationResult(
                status=Status.UNKNOWN,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.name,
            )

        # Layer 0: Custom / AI-discovered invariant families
        for fam in extra_invariants:
            witness = fam.evaluator(theory, target)
            if witness is not None:
                fam.refutations_count += 1
                return RefutationResult(
                    status=Status.REFUTED,
                    model_kind=f"invariant:{fam.name}",
                    witness=witness,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    backend=self.name,
                )

        # Layer 1: Exact infinite symbolic models
        symbolic_models = (
            ("free_semilattice", _eval_free_semilattice),
            ("free_comm_semigroup", _eval_free_comm_semigroup),
            ("free_semigroup", _eval_free_semigroup),
        )
        for model_name, fn in symbolic_models:
            if not _holds_symbolic(target, fn) and all(
                _holds_symbolic(ax, fn) for ax in theory.axioms
            ):
                return RefutationResult(
                    status=Status.REFUTED,
                    model_kind="syntactic",
                    witness={"model": model_name},
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    backend=self.name,
                )

        for a, b, c in _INFINITE_LINEAR_PARAMS:
            fn = lambda term, a=a, b=b, c=c: _eval_linear_coeffs(term, a, b, c, None)
            if not _holds_symbolic(target, fn) and all(
                _holds_symbolic(ax, fn) for ax in theory.axioms
            ):
                return RefutationResult(
                    status=Status.REFUTED,
                    model_kind="affine_Z",
                    witness={"ring": "Z", "a": a, "b": b, "c": c},
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    backend=self.name,
                )

        # Layer 2: Exact symbolic affine models over Z/mZ
        moduli = [m for m in (2, 3, 4, 5, 6, 7) if m <= max_modulus]
        for m in moduli:
            for a, b, c in itertools.product(range(m), repeat=3):
                fn = lambda term, a=a, b=b, c=c, m=m: _eval_linear_coeffs(term, a, b, c, m)
                if not _holds_symbolic(target, fn) and all(
                    _holds_symbolic(ax, fn) for ax in theory.axioms
                ):
                    return RefutationResult(
                        status=Status.REFUTED,
                        model_kind="affine_mod",
                        witness={"modulus": m, "a": a, "b": b, "c": c},
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        backend=self.name,
                    )

        # Layer 3a: Curated small finite Cayley tables
        max_vars = max(
            len(target.var_set()),
            max((len(ax.var_set()) for ax in theory.axioms), default=0),
        )
        for label, table in _CURATED_TABLES:
            n = table.shape[0]
            if n > max_domain_size:
                continue
            # Keep vectorized grid bounded (n**k <= 16384)
            if n**max_vars > 16384:
                continue
            if _theory_refuted_by_table(theory, target, table):
                return RefutationResult(
                    status=Status.REFUTED,
                    model_kind="cayley",
                    witness={"label": label, "size": int(n), "table": table.tolist()},
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    backend=self.name,
                )

        # Layer 3b: Fast randomized Cayley search for size 3..max_domain_size
        if self.random_trials > 0 and max_domain_size >= 3:
            rng = np.random.default_rng(self.seed)
            for n in range(3, max_domain_size + 1):
                if n**max_vars > 4096:
                    continue
                for _ in range(self.random_trials):
                    table = rng.integers(0, n, size=(n, n), dtype=np.int16)
                    if _theory_refuted_by_table(theory, target, table):
                        return RefutationResult(
                            status=Status.REFUTED,
                            model_kind="cayley_random",
                            witness={"size": int(n), "table": table.tolist()},
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            backend=self.name,
                        )

        return RefutationResult(
            status=Status.UNKNOWN,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.name,
        )
