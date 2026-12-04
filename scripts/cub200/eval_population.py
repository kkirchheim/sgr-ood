#!/usr/bin/env python3
"""
Evaluate all individuals from a constraint mining run on the full test suite.

Usage:
    python eval_population.py run_dir=outputs/random-qwen-era device=cuda
"""

import hashlib
import json
import logging
import os
import pickle
import sys
from pathlib import Path

import hydra
import pandas as pd
import torch
from omegaconf import OmegaConf
from pytorch_ood.utils import fix_random_seed
from tqdm.auto import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cub200"))

from compiler import ConstraintCompiler
from shared import build_domain
from shared import compile_constraints, evaluate_constraint_set, load_scene_graph

log = logging.getLogger(__name__)


def create_category_value_map(cfg):
    # mirrors cub200/test.py::create_category_value_map (kept in sync manually --
    # cub200 has no preprocess.py equivalent to import, unlike celeb-a/rival10)
    return {
        "label": {
            k.replace(" ", "_").replace("-", "_"): n for n, k in enumerate(cfg.classes)
        },
        "size": {
            "small": 0,
            "medium": 1,
            "large": 2,
        },
        "location": {
            "center": 0,
            "upper_right": 1,
            "upper_left": 2,
            "lower_left": 3,
            "lower_right": 4,
        },
        "aspect": {
            "wide": 2,
            "tall": 0,
            "square": 1,
        },
        "rel_position": {
            "left": 2,
            "right": 3,
            "above": 1,
            "below": 0,
        },
        "containment": {
            "inside": 1,
            "outside": 0,
        },
        "color": {
            c: n
            for n, c in enumerate(["grey", "black", "yellow", "brown", "white", "buff"])
        },
        "pattern": {
            p: n for n, p in enumerate(["solid", "striped", "plain", "multi_colored"])
        },
    }


@hydra.main(config_path="../../cub200/config", config_name="test.yaml", version_base="1.2")
def main(cfg):
    from myevo.individual import ConstraintSet

    fix_random_seed(cfg.seed if hasattr(cfg, "seed") else 1234)

    run_dir = Path(cfg.run_dir).resolve()
    output_path = Path(cfg.output) if cfg.output is not None else run_dir / "population_eval.csv"
    cache_path = Path(cfg.cache) if cfg.cache is not None else run_dir / "population_eval_cache.json"

    log.info(f"Evaluating population from {run_dir}")
    log.info(f"Output: {output_path}")

    category_value_map = create_category_value_map(cfg)
    attribute_index_map = {k: n for n, k in enumerate(cfg.attributes + cfg.relations)}
    compiler = ConstraintCompiler(attribute_index_map, category_value_map)

    domain = build_domain(category_value_map, cfg.attributes, cfg.relations, loss=cfg.mln.loss)

    device = torch.device(cfg.device)

    dino = cfg.paths.predictions_dino
    m = cfg.max_objects
    log.info(f"Loading scene graphs from {dino}")

    train_graph = load_scene_graph(cfg.mln.train_on, dino, m)
    id_graph = load_scene_graph(cfg.validate_on, dino, m)
    ood_graphs = {ds: load_scene_graph(ds, dino, m) for ds in cfg.datasets}

    log.info(f"Train: {cfg.mln.train_on}, ID: {cfg.validate_on}")
    log.info(f"OOD datasets: {list(ood_graphs.keys())}")

    cache = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
        log.info(f"Loaded cache with {len(cache)} entries")

    # Sharding (scripts/popeval-sharded.sh): `+n_shards=K +shard=i` evaluates only the
    # signatures whose md5 falls into shard i and writes its own cache file next to the main one;
    # a final unsharded run over the merged cache then only assembles the CSV.
    n_shards, shard = int(cfg.get("n_shards", 1)), int(cfg.get("shard", 0))
    if n_shards > 1:
        cache_path = cache_path.with_name(f"{cache_path.stem}.shard{shard}.json")
        output_path = output_path.with_name(f"{output_path.stem}.shard{shard}.csv")

    def mine(sig):
        return n_shards == 1 or int(hashlib.md5(sig.encode()).hexdigest(), 16) % n_shards == shard

    rows = []
    # state-{g}.pkl holds the population of generation g+1: evo.py saves state *after*
    # vary() has replaced self.population. The sampled initial population is saved
    # separately as state-initial-population.pkl, which the numeric glob never matched, so
    # this pass used to start one generation late and skip generation 0 entirely.
    initial_state = run_dir / "state-initial-population.pkl"
    state_files = ([initial_state] if initial_state.is_file() else []) + sorted(
        run_dir.glob("state-[0-9]*.pkl")
    )
    log.info(f"Found {len(state_files)} state files")

    class ConstraintSetUnpickler(pickle.Unpickler):
        """Custom unpickler that maps evo.Individual to myevo.individual.ConstraintSet"""
        def find_class(self, module, name):
            if name == "Individual" and module == "evo":
                return ConstraintSet
            return super().find_class(module, name)

    first_pop_size = 0
    if state_files:
        with open(state_files[0], "rb") as f:
            first_pop_size = len(ConstraintSetUnpickler(f).load()["population"])
    total_individuals = len(state_files) * first_pop_size
    cached_count = 0
    evaluated_count = 0
    failed_count = 0

    with logging_redirect_tqdm():
        pbar = tqdm(total=total_individuals, desc="Evaluating population", unit="ind")

        for state_file in state_files:
            stem = state_file.stem
            generation = (
                0 if stem.endswith("initial-population") else int(stem.split("-")[1]) + 1
            )

            with open(state_file, "rb") as f:
                state = ConstraintSetUnpickler(f).load()
            population = state["population"]

            for idx, individual in enumerate(population):
                sig = individual.signature()
                pbar.set_description(f"Gen {generation:03d} | Pop {idx:03d}/{len(population)}")

                # a failed evaluation (None, e.g. a transient CUDA OOM) is retried
                if cache.get(sig) is None and mine(sig):
                    try:
                        log.info(f"[Gen {generation:03d} Ind {idx:03d}] Evaluating {len(individual.constraints)} constraints (signature: {sig[:50]}...)")
                        constraints = compile_constraints(compiler, individual.constraints)
                        cache[sig] = evaluate_constraint_set(
                            device, cfg.mln, constraints, domain,
                            train_graph, id_graph, ood_graphs,
                            log=log,
                        )
                        evaluated_count += 1
                    except Exception as e:
                        log.warning(f"Gen {generation} ind {idx}: {e}")
                        cache[sig] = None
                        failed_count += 1
                else:
                    cached_count += 1

                result = cache.get(sig)
                if result is None:
                    pbar.update(1)
                    continue

                for ds, metrics in result.items():
                    rows.append({
                        "generation": generation,
                        "individual_idx": idx,
                        "signature": sig,
                        "n_constraints": len(individual.constraints),
                        "dataset": ds,
                        **metrics,
                    })

                pbar.update(1)

            cache_path.write_text(json.dumps(cache))

        pbar.close()
    log.info(f"\nEvaluation summary: {evaluated_count} new, {cached_count} cached, {failed_count} failed")

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info(f"Saved {len(rows)} rows to {output_path}")

    log.info("\nSummary by dataset:")
    for ds in cfg.datasets:
        ds_df = df[df["dataset"] == ds]
        if len(ds_df) > 0:
            log.info(f"  {ds}: AUROC {ds_df['AUROC'].mean():.2f} ± {ds_df['AUROC'].std():.2f}")


if __name__ == "__main__":
    main()
