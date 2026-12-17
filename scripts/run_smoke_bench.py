"""Smoke benchmark: run the dual oracle over canonical magma laws + famous laws."""

from __future__ import annotations

import argparse
from pathlib import Path

from eqworld import (
    FAMOUS_MAGMA_LAWS,
    WorldEngine,
    enumerate_canonical_laws,
    run_implication_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run eqworld Milestone 1 smoke benchmark.")
    parser.add_argument("--max-ops", type=int, default=2, help="Max total ops for enumerated laws")
    parser.add_argument("--include-famous", action="store_true", default=True)
    parser.add_argument("--save", type=Path, default=Path("experiments/smoke_v0"))
    args = parser.parse_args()

    laws = enumerate_canonical_laws(max_ops=args.max_ops)
    if args.include_famous:
        seen = set(laws)
        for eq in FAMOUS_MAGMA_LAWS.values():
            if eq not in seen:
                laws.append(eq)
                seen.add(eq)

    engine = WorldEngine()
    print(f"Prover backend : {engine.prover.name}")
    print(f"Refuter backend: {engine.refuter.name}")
    print(f"Laws in pool   : {len(laws)} ({len(laws) * (len(laws) - 1)} directed pairs)")

    summary = run_implication_benchmark(laws, engine=engine, output_dir=args.save)

    print("\n--- Benchmark Summary ---")
    print(f"Elapsed        : {summary.elapsed_sec:.2f}s")
    print(f"Proved         : {summary.proved}")
    print(f"Refuted        : {summary.refuted}  {summary.refutation_breakdown}")
    print(f"Unknown (hard) : {summary.unknown}  (frontier for AI cut-intro / invariant discovery)")
    print(f"Decided ratio  : {summary.decided_ratio:.1%}")

    if summary.unknown_pairs:
        print("\nSample UNKNOWN frontier pairs:")
        for i, j in summary.unknown_pairs[:8]:
            print(f"  [{i} -> {j}]  ({laws[i]})  ?=>  ({laws[j]})")


if __name__ == "__main__":
    main()
