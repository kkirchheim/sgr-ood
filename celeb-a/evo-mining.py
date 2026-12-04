#!/usr/bin/env python3
import logging
import os
import time

import hydra
from mpi4py import MPI
from pytorch_ood.utils import fix_random_seed

import sys

sys.path.append('../')

from evo import worker_node, EvolutionarySearch, TAG_STOP

from compiler import ConstraintCompiler

from shared import build_domain
from shared import assign_local_gpu, get_output_dir, get_machine_lock_file
from preprocess import create_category_value_map

assign_local_gpu()

log = logging.getLogger(f"rank-{MPI.COMM_WORLD.Get_rank():03d}")


@hydra.main(config_path="config", config_name="evo-mining.yaml", version_base="1.2")
def main(cfg):
    fix_random_seed(cfg.seed)

    category_value_map = create_category_value_map(cfg.classes)

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Safety check (need at least 2 ranks: 1 master + 1 worker)
    if size < 2:
        if rank == 0:
            log.error("Error: Run with at least 2 processes.")
        return

    # 1) Build the maps your compiler needs
    attribute_index_map = {k: n for n, k in enumerate(cfg.attributes + cfg.relations)}

    compiler = ConstraintCompiler(
        attribute_index_map, category_value_map,
        grounding=cfg.objective.mln.get("grounding", "leading"),
    )

    unary_preds = cfg.attributes
    binary_preds = cfg.relations
    operators = cfg.operators

    sampler = hydra.utils.instantiate(
        cfg.sampler, unary_preds, binary_preds, operators, compiler
    )

    mutation_op = hydra.utils.instantiate(
        cfg.mutation,
        unary_predicates=unary_preds,
        binary_predicates=binary_preds,
        category_value_map=category_value_map,
        operators=operators,
        sampler=sampler,
    )

    selector = hydra.utils.instantiate(cfg.selector)

    crossover_op = hydra.utils.instantiate(cfg.crossover)

    domain = build_domain(category_value_map, cfg.attributes, cfg.relations, loss=cfg.objective.mln.loss)

    objective = hydra.utils.instantiate(
        cfg.objective, domain=domain, compiler=compiler,
        binary_channels=None if domain.binary_channels is None else sorted(domain.binary_channels),
    )
    objective.cfg = cfg

    if rank == 0:
        if "debug" in cfg and cfg.debug:
            logging.getLogger().setLevel(logging.DEBUG)
            log.setLevel(logging.DEBUG)

        master_node(cfg, selector, sampler)
        time.sleep(5)
        log.info(f"Terminating master")
    else:
        try:
            debug_run = cfg.get("debug", False)
            if debug_run:
                logging.getLogger().setLevel(logging.DEBUG)
                log.setLevel(logging.DEBUG)

            worker_node(
                cfg,
                objective=objective,
                crossover_op=crossover_op,
                mutation_op=mutation_op,
                sampler=sampler,
            )
        except Exception as e:
            log.exception(e)
            raise e

    # clear old file locks
    if os.path.exists(get_machine_lock_file()):
        os.remove(get_machine_lock_file())


def master_node(cfg, selector, sampler):
    comm = MPI.COMM_WORLD
    size = comm.Get_size()

    active_workers = size - 1
    log.info(f"Hello from master, workers: {active_workers}")
    log.info(f"{get_output_dir()}")

    time.sleep(4)

    resume_from = cfg.get("resume_from", None)

    optimizer = EvolutionarySearch(
        seed=cfg.seed,
        selector=selector,
        sampler=sampler,
        n_generations=cfg.n_generations,
        population_size=cfg.population_size,
        deterministic_rng=cfg.get("deterministic_rng", False),
    )


    optimizer.run(resume_from)

    for worker_id in range(1, size):
        log.info(f"Terminating worker {worker_id}")
        comm.send(None, dest=worker_id, tag=TAG_STOP)


if __name__ == "__main__":
    main()
