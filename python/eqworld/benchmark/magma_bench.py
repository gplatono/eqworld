"""Magma implication matrix benchmark harness (`Law_i ⇒ Law_j?`)."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eqworld.core.types import Equation, Status, Theory
from eqworld.engine import WorldEngine

# Matrix cell codes for compact NPZ storage
CELL_UNKNOWN = 0
CELL_PROVED = 1
CELL_REFUTED = -1


@dataclass
class BenchmarkSummary:
    num_laws: int
    total_pairs: int
    proved: int
    refuted: int
    unknown: int
    refutation_breakdown: dict[str, int] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    matrix: np.ndarray | None = None
    unknown_pairs: list[tuple[int, int]] = field(default_factory=list)

    @property
    def decided_ratio(self) -> float:
        return (self.proved + self.refuted) / self.total_pairs if self.total_pairs else 1.0


def run_implication_benchmark(
    laws: list[Equation],
    engine: WorldEngine | None = None,
    *,
    max_iters: int = 5,
    max_nodes: int = 20_000,
    max_domain_size: int = 4,
    max_modulus: int = 5,
    output_dir: Path | None = None,
) -> BenchmarkSummary:
    """Evaluate all off-diagonal implication pairs `(laws[i] ⊢ laws[j]?)`."""
    eng = engine or WorldEngine()
    n = len(laws)
    matrix = np.zeros((n, n), dtype=np.int8)
    np.fill_diagonal(matrix, CELL_PROVED)

    proved = 0
    refuted = 0
    unknown = 0
    ref_breakdown: Counter[str] = Counter()
    unknown_pairs: list[tuple[int, int]] = []
    records: list[dict[str, Any]] = []

    t0 = time.perf_counter()

    for i, law_i in enumerate(laws):
        theory = Theory.from_law(law_i, name=f"L{i}")
        for j, law_j in enumerate(laws):
            if i == j:
                continue
            res = eng.query(
                theory,
                law_j,
                max_iters=max_iters,
                max_nodes=max_nodes,
                max_domain_size=max_domain_size,
                max_modulus=max_modulus,
            )
            if res.status == Status.PROVED:
                matrix[i, j] = CELL_PROVED
                proved += 1
            elif res.status == Status.REFUTED:
                matrix[i, j] = CELL_REFUTED
                refuted += 1
                kind = res.refutation.model_kind if res.refutation else "unknown"
                ref_breakdown[kind] += 1
            else:
                matrix[i, j] = CELL_UNKNOWN
                unknown += 1
                unknown_pairs.append((i, j))

            if output_dir is not None:
                records.append(
                    {
                        "i": i,
                        "j": j,
                        "status": res.status.value,
                        "model_kind": res.refutation.model_kind if res.refutation else "",
                        "proof_iters": res.proof.iterations if res.proof else 0,
                        "elapsed_ms": round(res.elapsed_ms, 3),
                    }
                )

    elapsed_sec = time.perf_counter() - t0
    total_pairs = n * (n - 1)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_dir / "implication_matrix.npz",
            matrix=matrix,
            laws=np.array([str(law) for law in laws], dtype=object),
        )
        with (output_dir / "results.jsonl").open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")

    return BenchmarkSummary(
        num_laws=n,
        total_pairs=total_pairs,
        proved=proved,
        refuted=refuted,
        unknown=unknown,
        refutation_breakdown=dict(ref_breakdown),
        elapsed_sec=elapsed_sec,
        matrix=matrix,
        unknown_pairs=unknown_pairs,
    )
