"""Reconstruct per-seed Celeb-A Grounding DINO detection JSONs (seeds 1-9)
from the already-cached seed-0 extraction, WITHOUT re-running Grounding DINO.

Background (see experiments/2026-09-16-celeba-scene-graph-seed-mismatch-fix.md):
`extract.py` used to hardcode a local `seed = 0` and was only ever run once,
so every "seed" in `test.py` loaded the same fixed `CelebA-{train,test}-
split-0` scene-graph tensors, while `train.py`'s classifiers/neural features
are correctly re-split per seed (`random_split(seed=s)`, a different
partition every seed). This desyncs every `MLN+X` fusion detector's per-image
pairing for seeds 1-9.

The fix doesn't need a GPU rerun: the existing seed-0 extraction already
covers the *entire* CelebA pool (train 150k + valid 2,599 + test 50k =
202,599 images, exactly the full dataset), and `torch.utils.data.random_split`
is deterministic given the same generator seed. So for any seed s, replaying
`random_split(seed=s)` offline recovers exactly which already-detected image
lands in each position -- this script does that: it builds one
global-row -> detection lookup from the three existing seed-0 JSONs, then
re-partitions it into new `predictions-CelebA-{split}-split-{s}.json` files
for s = 1..9. It only ever ADDS new `-split-{s}` files; the existing
`-split-0` files are never opened for writing.

Usage: run from celeb-a/ (needs `dataset`/`shared` importable, matches this
project's scripts/-relocation convention):
    cd celeb-a && python ../scripts/celeb-a/rebuild_seeded_scene_graphs.py
"""
import json
import os
import sys
from os.path import join

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "celeb-a"))

import hydra
import torch
from torch.utils.data import random_split

from dataset import CelebA

SPLIT_SIZES = {"train": 150000, "valid": 2599, "test": 50000}
SEEDS_TO_REBUILD = range(1, 10)


def compute_split(data, seed):
    train, valid, test = random_split(
        data, [SPLIT_SIZES["train"], SPLIT_SIZES["valid"], SPLIT_SIZES["test"]],
        generator=torch.Generator().manual_seed(seed),
    )
    return {"train": train, "valid": valid, "test": test}


def build_global_lookup(pred_dir, seed0_splits, n_total):
    """global_row -> {"predictions": ..., "img_size": ...}, from the three
    existing seed-0 JSON files."""
    lookup = {}
    for split_name, subset in seed0_splits.items():
        json_path = join(pred_dir, f"predictions-CelebA-{split_name}-split-0.json")
        with open(json_path) as f:
            entries = json.load(f)
        for entry in entries:
            global_row = subset.indices[entry["index"]]
            assert global_row not in lookup, f"duplicate global row {global_row}"
            lookup[global_row] = {
                "predictions": entry["predictions"],
                "img_size": entry["img_size"],
            }

    assert len(lookup) == n_total, f"expected {n_total} images, got {len(lookup)}"
    assert set(lookup.keys()) == set(range(n_total)), "gaps in global row coverage"
    return lookup


def partition_for_seed(lookup, subset):
    """Re-emit `lookup` entries in `subset`'s local order, as a fresh JSON-ready list."""
    out = []
    for local_idx, global_row in enumerate(subset.indices):
        src = lookup[global_row]
        out.append({
            "index": local_idx,
            "predictions": src["predictions"],
            "img_size": src["img_size"],
        })
    return out


def existing_file_is_valid(path, expected_n):
    """A prior interrupted run can leave a truncated JSON file behind (seen in
    practice: a 2-minute foreground timeout killed the process mid-`json.dump`).
    Treat a file as reusable only if it fully parses and has exactly the
    expected number of entries with the right index coverage; otherwise
    delete it so it gets rebuilt rather than silently reused."""
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            data = json.load(f)
    except json.JSONDecodeError:
        print(f"  {path} is corrupt (truncated write?), deleting and rebuilding")
        os.remove(path)
        return False
    if len(data) != expected_n or sorted(e["index"] for e in data) != list(range(expected_n)):
        print(f"  {path} has wrong entry count/index coverage, deleting and rebuilding")
        os.remove(path)
        return False
    return True


@hydra.main(config_path="../../celeb-a/config", config_name="evo-mining.yaml", version_base="1.2")
def main(cfg):
    pred_dir = cfg.paths.predictions_dino
    data = CelebA(root=join(cfg.paths.datasets, "celeba"))
    n_total = len(data)
    print(f"CelebA dataset length: {n_total}")

    seed0_splits = compute_split(data, seed=0)
    lookup = build_global_lookup(pred_dir, seed0_splits, n_total)
    print(f"Built global lookup: {len(lookup)} images")

    # --- correctness gate: round-trip seed 0 through the lookup and diff
    # against the ORIGINAL seed-0 JSONs before trusting anything downstream ---
    for split_name, subset in seed0_splits.items():
        rebuilt = partition_for_seed(lookup, subset)
        orig_path = join(pred_dir, f"predictions-CelebA-{split_name}-split-0.json")
        with open(orig_path) as f:
            original = json.load(f)
        rebuilt_by_idx = {e["index"]: e for e in rebuilt}
        original_by_idx = {e["index"]: e for e in original}
        assert rebuilt_by_idx == original_by_idx, (
            f"seed-0 round-trip mismatch for split '{split_name}' -- "
            f"the global lookup table is wrong, refusing to proceed"
        )
        print(f"Round-trip check OK for seed-0 '{split_name}' ({len(rebuilt)} entries)")

    # --- build seeds 1-9 (resumable: skip a split whose file already fully
    # and correctly exists, e.g. from a prior interrupted run) ---
    for seed in SEEDS_TO_REBUILD:
        print(f"Building seed {seed} ...")
        splits = compute_split(data, seed=seed)
        for split_name, subset in splits.items():
            out_path = join(pred_dir, f"predictions-CelebA-{split_name}-split-{seed}.json")
            if existing_file_is_valid(out_path, len(subset)):
                print(f"  {out_path} already exists and is valid, skipping")
                continue
            out = partition_for_seed(lookup, subset)
            with open(out_path, "w") as f:
                json.dump(out, f, indent=2)
            print(f"  wrote {out_path} ({len(out)} entries)")

    print("Done. Run preprocess.py next to materialize the .graph.pt tensors.")


if __name__ == "__main__":
    main()
