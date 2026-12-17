"""End-to-end tests for WorldEngine and implication benchmark harness."""

from pathlib import Path

from eqworld.benchmark.magma_bench import CELL_PROVED, CELL_REFUTED, run_implication_benchmark
from eqworld.core.terms import FAMOUS_MAGMA_LAWS, parse_equation
from eqworld.core.types import Status, Theory
from eqworld.engine import WorldEngine


def test_engine_dual_oracle_soundness_on_known_pairs() -> None:
    engine = WorldEngine()

    # Known true implications
    assert (
        engine.query(
            Theory.from_law(FAMOUS_MAGMA_LAWS["left_projection"]),
            FAMOUS_MAGMA_LAWS["associative"],
        ).status
        == Status.PROVED
    )
    assert (
        engine.query(
            Theory.from_law(FAMOUS_MAGMA_LAWS["constant"]),
            FAMOUS_MAGMA_LAWS["medial"],
        ).status
        == Status.PROVED
    )

    # Known false implications
    assert (
        engine.query(
            Theory.from_law(FAMOUS_MAGMA_LAWS["commutative"]),
            FAMOUS_MAGMA_LAWS["associative"],
        ).status
        == Status.REFUTED
    )
    assert (
        engine.query(
            Theory.from_law(FAMOUS_MAGMA_LAWS["associative"]),
            FAMOUS_MAGMA_LAWS["idempotent"],
        ).status
        == Status.REFUTED
    )


def test_implication_benchmark_runs_and_writes_artifacts(tmp_path: Path) -> None:
    laws = [
        parse_equation("x = y"),
        parse_equation("x * y = x"),
        parse_equation("x * y = y * x"),
        parse_equation("x * (y * z) = (x * y) * z"),
        parse_equation("x = x * x"),
    ]
    summary = run_implication_benchmark(laws, output_dir=tmp_path)
    assert summary.num_laws == 5
    assert summary.total_pairs == 20
    assert summary.matrix is not None
    # Singleton (0) implies every law
    assert all(summary.matrix[0, j] == CELL_PROVED for j in range(5))
    # Commutativity (2) does NOT imply associativity (3)
    assert summary.matrix[2, 3] == CELL_REFUTED
    assert (tmp_path / "implication_matrix.npz").exists()
    assert (tmp_path / "results.jsonl").exists()
