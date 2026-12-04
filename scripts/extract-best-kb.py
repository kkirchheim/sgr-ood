#!/usr/bin/env python3
"""Write a mining run's best knowledge base to `config/constraints/<name>.yaml`.

The selection rule is the one used for the locked-in knowledge bases (see the held-out
evaluation in `experiments/2026-07-21-cub200-rival10-n-examples-ablation.md`): the
individual with the highest *validation* AUROC in the final generation's `stats` file, ties
broken towards the smaller constraint set. Note that this is not the same as the highest
`fitness` on RIVAL-10, whose objective subtracts `alpha * complexity` with alpha=1e-5.

A `signature` is the individual's constraints joined by ";", so no pickle is needed.
`--verify` re-derives the three locked knowledge bases and diffs them against the committed
YAML, which is what establishes that this script implements the rule that was used by hand.

Usage:
  extract-best-kb.py <run_dir> --dataset celeb-a --name top-nex2-seed1235
  extract-best-kb.py --verify
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]

# dataset -> (locked run directory, the KB file it produced)
LOCKED = {
    "celeb-a": ("celeba-nex2-qwen8b-o5-batch-div10", "top-nex2.yaml"),
    "cub200": ("cub200-nex2-qwen8b-o5-batch-div10", "top-nex2.yaml"),
    "rival10": ("rival10-nex2-qwen8b-o5-batch-div10-pop1k", "top-nex2-pop1k.yaml"),
}


def best_kb(run_dir: Path, generation: int | None = None) -> tuple[list[str], pd.Series]:
    stats = sorted(run_dir.glob("stats-[0-9]*.csv"))
    if not stats:
        sys.exit(f"no stats-*.csv in {run_dir}")
    path = stats[-1] if generation is None else run_dir / f"stats-{generation:05d}.csv"
    if not path.is_file():
        sys.exit(f"missing {path}")
    df = pd.read_csv(path)
    best = df.sort_values(["auroc", "complexity"], ascending=[False, True]).iloc[0]
    constraints = [c.strip() for c in str(best["signature"]).split(";") if c.strip()]
    # Runs before 2026-11-04 could write a stale signature (one naming a constraint the individual
    # no longer had; see tests/test_signature_consistency.py). `size` is the real constraint count,
    # so a mismatch means the KB below is not the one that was scored: recover it from the state
    # pickle instead.
    if "size" in best and int(best["size"]) != len(constraints):
        sys.exit(f"{path}: best row has size {int(best['size'])} but a {len(constraints)}-constraint "
                 f"signature (stale signature); take its constraints from the state pickle")
    return constraints, best


def verify() -> int:
    failures = 0
    for dataset, (run, kb_file) in LOCKED.items():
        run_dir = REPO / dataset / "outputs" / run
        committed = REPO / dataset / "config" / "constraints" / kb_file
        if not run_dir.is_dir() or not committed.is_file():
            print(f"  {dataset}: SKIP (missing {run_dir if not run_dir.is_dir() else committed})")
            continue
        derived, best = best_kb(run_dir)
        expected = yaml.safe_load(committed.read_text())
        ok = derived == expected
        failures += not ok
        print(f"  {dataset}: {'OK' if ok else 'MISMATCH'} "
              f"({len(derived)} constraints, val AUROC {best['auroc'] * 100:.2f})")
        if not ok:
            for i, (a, b) in enumerate(zip(derived, expected)):
                if a != b:
                    print(f"    [{i}] derived : {a}\n    [{i}] committed: {b}")
            if len(derived) != len(expected):
                print(f"    lengths differ: {len(derived)} vs {len(expected)}")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", type=Path)
    ap.add_argument("--dataset", choices=sorted(LOCKED) + ["coco"])
    ap.add_argument("--name", help="basename for config/constraints/<name>.yaml")
    ap.add_argument("--generation", type=int, default=None)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    if args.verify:
        print("verifying the selection rule against the locked-in knowledge bases:")
        return 1 if verify() else 0

    if not (args.run_dir and args.dataset and args.name):
        ap.error("run_dir, --dataset and --name are required unless --verify")

    constraints, best = best_kb(args.run_dir.resolve(), args.generation)
    out = REPO / args.dataset / "config" / "constraints" / f"{args.name}.yaml"
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    out.write_text(yaml.safe_dump(constraints, default_flow_style=False, sort_keys=False,
                                  width=10**6))
    print(f"{args.run_dir.name}: {len(constraints)} constraints, "
          f"val AUROC {best['auroc'] * 100:.2f} -> {out.relative_to(REPO)}")
    for c in constraints:
        print(f"  {c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
