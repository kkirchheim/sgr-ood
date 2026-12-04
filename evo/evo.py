"""
Evolutionary algorithm using MPI
"""

import copy
import random
from abc import ABC, abstractmethod

from shared import (
    get_output_dir,
    Timer,
)

try:
    from mpi4py import MPI
except ImportError:
    print(f"mpi not installed, there might be problems")

import math
import time
import pickle
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple
import numpy as np
import logging as log
from typing import List, Dict

import pandas as pd
from mpi4py import MPI


log = logging.getLogger(__name__)

# MPI Tags
TAG_FITNESS = 0
TAG_STOP = 1
TAG_XOVER = 2
TAG_SAMPLE = 3


class Individual(ABC):
    """
    Encapsulates a candidate solution: a set of constraint strings.
    """

    def copy(self) -> "Individual":
        return copy.deepcopy(self)


    def __repr__(self):
        return f"Individual<{self.signature()}>"

    @abstractmethod
    def signature(self) -> str:
        """
        Create a *canonical* representation of the constraint set.
        We can just sort the strings and join them.
        """
        pass


class Selector(ABC):
    """
    The selector selects individuals
    """

    @abstractmethod
    def select(self, individuals: List[Individual], metrics : List[Dict]) -> List[Individual]:
        pass


class ObjectiveFunctionSelector(Selector):
    """
    Selects based on value of the given metric, which should be the fitness
    """

    def __init__(self, survival_rate, metric="fitness"):
        self.survival_rate = survival_rate
        self.metric = metric

    def select(
        self, individuals: List[Individual], results: List[Dict]
    ) -> List[Individual]:
        fitnesses = [r[self.metric] for r in results]

        ranked_pop = sorted(
            zip(individuals, fitnesses), key=lambda x: x[1], reverse=True
        )

        survivors = [
            x[0]
            for x in ranked_pop[: (len(individuals) // int(1 / self.survival_rate))]
        ]

        # print top 10
        for n, (ind, fit) in enumerate(ranked_pop[:10]):
            log.info(f"Top {n}: {fit:.05f} -> {ind}")

        return survivors


class ParetoFrontSelector(Selector):
    """
    NSGA-II selection based on pareto front, always include one extreme point per metric
    when first fron is too large
    """

    def __init__(
        self,
        survival_rate: float,
        metrics: List[str],
        directions: List[str],
        use_crowding_distance: bool = True,
        eps: float = 1e-12,
        drop_invalid: bool = True,
    ):
        self.metrics = metrics
        self.directions = directions
        self.survival_rate = survival_rate
        self.use_crowding_distance = use_crowding_distance
        self.eps = eps
        self.drop_invalid = drop_invalid

    def select(
        self, individuals: List["Individual"], results: List[Dict]
    ) -> List["Individual"]:
        df = pd.DataFrame(results)

        if self.drop_invalid:
            df = df[df.fitness > 0]
            log.info(f"Candidates after dropping invalid: {len(df)}")

        fronts = self.vectorized_non_dominated_sort(
            df, self.metrics, {m: d for m, d in zip(self.metrics, self.directions)}
        )

        survivors: List["Individual"] = []
        taken = set()
        target = len(individuals) // int(1 / self.survival_rate)

        if not self.use_crowding_distance:
            f = 0
            while len(survivors) < target:
                for ind in fronts[f]:
                    if ind not in taken:
                        survivors.append(individuals[ind])
                        taken.add(ind)
                        if len(survivors) >= target:
                            return survivors
                f += 1
            return survivors

        # Crowding with forced per-metric extremes inside truncated fronts
        for lvl, front in enumerate(fronts):
            if len(survivors) >= target:
                break
            rest_size = target - len(survivors)
            if rest_size <= 0:
                break

            if len(front) <= rest_size:
                add = [i for i in front if i not in taken]
                log.info(f"Front {lvl}: Adding {len(add)} individuals")
                survivors.extend([individuals[i] for i in add])
                taken.update(add)
                continue

            # Truncation needed
            front_df = df.loc[front]

            # 1) Force-include one extreme per metric within THIS front
            forced = set()
            for m, d in zip(self.metrics, self.directions):
                if d == "max":
                    best_val = front_df[m].max()
                    best_idx = front_df.index[front_df[m] >= best_val - self.eps]
                else:
                    best_val = front_df[m].min()
                    best_idx = front_df.index[front_df[m] <= best_val + self.eps]
                # choose one deterministically (keep all only if room allows)
                if len(best_idx) > 0:
                    forced.add(best_idx.sort_values().tolist()[0])

            forced = [i for i in forced if i not in taken]
            if len(forced) > rest_size:
                # Not enough room for all extremes. Keep one per metric by round-robin.
                forced = forced[:rest_size]

            survivors.extend([individuals[i] for i in forced])
            taken.update(forced)
            rest_size = target - len(survivors)
            if rest_size <= 0:
                log.info(f"Front {lvl}: Filled by forced extremes only")
                break

            # 2) Fill remaining slots by crowding distance excluding already taken
            distances = self.compute_crowding_distance_for_front(
                front_df,
                self.metrics,
                {m: d for m, d in zip(self.metrics, self.directions)},
                eps=self.eps,
            )

            # Drop already taken (including forced)
            distances = distances.drop(index=list(taken), errors="ignore")

            # If still more ∞ than space, keep any deterministically
            # sort by (-isinf, distance) so inf first, then by value
            order = pd.Series(~np.isinf(distances.values), index=distances.index)
            idx_fill = distances.sort_values(ascending=False).index
            # Stable reorder to put any non-inf last
            idx_fill = order.loc[idx_fill].sort_values().index

            idx_fill = list(idx_fill)[:rest_size]
            log.info(f"Front {lvl}: Adding {len(idx_fill)} by crowding")
            survivors.extend([individuals[i] for i in idx_fill])
            taken.update(idx_fill)

        return survivors

    @staticmethod
    def compute_crowding_distance_for_front(
        front_df: pd.DataFrame, metrics, directions, eps=1e-12
    ) -> pd.Series:
        n = front_df.shape[0]
        if n <= 2:
            return pd.Series(np.full(n, np.inf), index=front_df.index)

        dist = pd.Series(np.zeros(n, dtype=float), index=front_df.index)
        for m in metrics:
            asc = directions[m] == "min"
            sorted_idx = front_df[m].sort_values(ascending=asc).index.to_list()
            vals = front_df.loc[sorted_idx, m].to_numpy()
            f_min, f_max = vals[0], vals[-1]
            span = f_max - f_min
            if abs(span) <= eps:
                continue

            # mark all ties at boundaries as inf
            i = 0
            while i < n and abs(front_df.at[sorted_idx[i], m] - f_min) <= eps:
                dist.at[sorted_idx[i]] = np.inf
                i += 1
            j = n - 1
            while j >= 0 and abs(front_df.at[sorted_idx[j], m] - f_max) <= eps:
                dist.at[sorted_idx[j]] = np.inf
                j -= 1

            for k in range(1, n - 1):
                idx_k = sorted_idx[k]
                if np.isinf(dist.at[idx_k]):
                    continue
                prev_idx = sorted_idx[k - 1]
                next_idx = sorted_idx[k + 1]
                dist.at[idx_k] += (
                    front_df.at[next_idx, m] - front_df.at[prev_idx, m]
                ) / span
        return dist

    @staticmethod
    def vectorized_non_dominated_sort(df: pd.DataFrame, metrics, directions):
        data_arrays = [
            (-df[m].to_numpy() if directions[m] == "max" else df[m].to_numpy())
            for m in metrics
        ]
        points = np.column_stack(data_arrays)
        less_equal = points[:, None, :] <= points[None, :, :]
        strictly_less = points[:, None, :] < points[None, :, :]
        dominates_matrix = less_equal.all(axis=2) & strictly_less.any(axis=2)

        N = len(df)
        S = [[] for _ in range(N)]
        n = [0] * N
        for i in range(N):
            dominated_js = np.where(dominates_matrix[i, :])[0]
            for j in dominated_js:
                S[i].append(j)
                n[j] += 1

        indices = df.index.to_list()
        front = [i for i in range(N) if n[i] == 0]
        fronts = []
        while front:
            fronts.append([indices[x] for x in front])
            next_front = []
            for i in front:
                for j in S[i]:
                    n[j] -= 1
                    if n[j] == 0:
                        next_front.append(j)
            front = next_front
        return fronts


class MutationOperator(ABC):
    """
    Interface for mutation operators.
    """

    @abstractmethod
    def mutate(self, individual: Individual) -> Individual:
        pass


class CrossoverOperator(ABC):
    """
    Interface for crossover operators.
    """

    @abstractmethod
    def crossover(self, parent1: Individual, parent2: Individual) -> Individual:
        pass


class Sampler(ABC):
    """
    Sample new constraints
    """

    def __init__(self, **kwargs):
        self.generation = 0  # if you want to condition on epoch

    @abstractmethod
    def sample(self, *args, **kwargs) -> Individual:
        """
        generates a new constraint based on the list of existing constraints
        """
        pass


def derive_seed(*keys: int) -> int:
    """32-bit RNG seed that is a pure function of ``keys``, e.g. (run_seed, stream, index).

    Seeds built by addition (``seed + task_index``) overlap between nearby run seeds: task i
    of run 1236 gets the seed of task i+1 of run 1235, so the two runs sample the same
    individuals shifted by one. ``SeedSequence`` hashes the whole tuple, so neighbouring
    keys give unrelated streams.
    """
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1, dtype=np.uint32)[0])


def mpi_sample_initial_population(
    population_size: int,
    comm: MPI.Comm,
    num_workers: int,
    seed = 0,
    log_every: int = 10,
    deterministic_rng: bool = False,
) -> List["Individual"]:
    """
    Build the initial population in parallel across MPI workers.
    Workers reconstruct their own sampler from cfg to avoid pickling issues.
    """
    def _task_seed(task_index: int) -> int:
        # The additive seed is kept when deterministic_rng is off, so historical runs are unchanged.
        return derive_seed(seed, 0, task_index) if deterministic_rng else seed + task_index

    num_tasks = population_size
    next_task_index = 0
    active_workers = 0
    completed = 0
    results: List["Individual"] = [None] * population_size  # type: ignore
    t_start = time.time()

    log.info(f"Sampling initial population of {population_size} individuals with {num_workers - 1} MPI workers.")

    # Prime workers
    for worker_id in range(1, num_workers):
        if next_task_index >= num_tasks:
            break
        comm.send(
            {
                "task_index": next_task_index,
                "seed": _task_seed(next_task_index),
            },
            dest=worker_id,
            tag=TAG_SAMPLE,
        )
        next_task_index += 1
        active_workers += 1

    # Collect + keep sending
    while active_workers > 0:
        msg = comm.recv(source=MPI.ANY_SOURCE, tag=TAG_SAMPLE)
        worker_id = msg["worker_id"]
        idx = msg["task_index"]
        results[idx] = msg["individual"]
        active_workers -= 1
        completed += 1

        if completed % log_every == 0:
            elapsed = time.time() - t_start
            rate = completed / elapsed
            remaining = num_tasks - completed
            eta = remaining / rate if rate > 0 else float("inf")
            log.info(
                f"Initial population: {completed}/{num_tasks} ({completed/num_tasks:.0%}) "
                f"in {elapsed:.0f}s — ETA {eta:.0f}s"
            )

        if next_task_index < num_tasks:
            comm.send(
                {
                    "task_index": next_task_index,
                    "seed": _task_seed(next_task_index),
                },
                dest=worker_id,
                tag=TAG_SAMPLE,
            )
            next_task_index += 1
            active_workers += 1

    elapsed = time.time() - t_start
    log.info(f"Initial population sampling done: {completed} individuals in {elapsed:.1f}s")
    return results  # List[Individual]


def worker_node(cfg, objective: ObjectiveFunctionSelector, crossover_op: CrossoverOperator, mutation_op: MutationOperator, sampler: Sampler):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    log.info(f"Hello from worker {rank}")

    # Under deterministic_rng an individual's RNG stream is derived from its task index
    # alone. The default path folds `rank` into it, which ties the stream to whichever
    # worker the master's first-come-first-served dispatch happened to hand the task to,
    # so two runs of the same seed never agree.
    deterministic_rng = bool(cfg.get("deterministic_rng", False))
    if deterministic_rng:
        log.info(f"Worker {rank}: deterministic RNG enabled")

    while True:
        status = MPI.Status()
        task = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)

        if status.Get_tag() == TAG_FITNESS:
            log.debug(f"Worker {rank} received task {task}")

            results = objective.fitness(task)

            log.debug(f"worker {rank} computed {results} for {task}, sending")
            # Send result back to master
            comm.send(
                {
                    "worker_id": rank,
                    "output": {
                        "individual": task,
                        "fitness": results["fitness"],
                        "result": results,
                    },
                },
                dest=0,
                tag=0,
            )

        if status.Get_tag() == TAG_STOP:
            # Tag=1 signals "stop"
            log.info(f"Worker received tag, exiting.")
            break

        if status.Get_tag() == TAG_XOVER:
            # Tag signals crossover
            log.debug(f"Worker {rank} received task {task}")
            parent1 = task["parent1"]
            parent2 = task["parent2"]
            child = parent1

            # Crossover and mutation were never reseeded, so a child depended on how many
            # tasks this worker had already handled. With a task-carried seed it is a pure
            # function of its parents and its index within the generation.
            if "seed" in task:
                random.seed(task["seed"])
                np.random.seed(task["seed"] % (2**32 - 1))

            try:
                child = crossover_op.crossover(parent1, parent2)
                # log.debug(f"crossover: {parent1} + {parent2} -> {child}")
                child = mutation_op.mutate(child)
                # log.debug(f"mutation: {child} -> {child}")
                log.debug(f"Sending result to master")
            except Exception as e:
                log.exception(e)

            comm.send(
                {
                    "worker_id": rank,
                    "output": {
                        "task": task,
                        "result": child,
                    },
                },
                dest=0,
                tag=2,
            )
        if status.Get_tag() == TAG_SAMPLE:
            # initial sampling
            # num_constraints = task["num_constraints"]
            task_index = task["task_index"]
            seed = task.get("seed", 0)
            if not deterministic_rng:
                seed += rank * 10_000_000

            # Deterministic seeding per task (+ worker, unless deterministic_rng)
            random.seed(seed)
            np.random.seed(seed % (2**32 - 1))

            individual = sampler.sample()
            #constraints = []
            #for n in range(num_constraints):
            #    c = sampler.sample(constraints)
            #    log.info(f"Worker {rank} sampled [{n}/{num_constraints}]: '{c}'")
            #    constraints.append(c)
            #individual = Individual(constraints)

            comm.send(
                {
                    "worker_id": rank,
                    "task_index": task_index,
                    "individual": individual,
                },
                dest=0,
                tag=3,
            )

    log.info(f"Worker {rank} exiting")


def mpi_recombine_and_mutate(survivors, population_size, log_every=10, seed=None, generation=0):
    """
    Create new population using several MPI workers.
    """
    comm = MPI.COMM_WORLD
    size = comm.Get_size()  # total processes
    rank = comm.Get_rank()  # this should be 0 for master
    assert rank == 0, "This function should only run on the master process."

    t_start = time.time()

    new_population = copy.deepcopy(survivors)
    # Under deterministic_rng children are placed at their own index rather than appended
    # in arrival order, so the population -- and every selection that reads it -- does not
    # depend on which worker finished first.
    children: List[Any] = [None] * (population_size - len(new_population))
    tasks_to_submit = population_size - len(new_population)
    individuals_to_generate = population_size - len(new_population)
    tasks_completed = 0
    child_index = 0

    def _make_task(parent1, parent2):
        """Task for one child, carrying its own seed when determinism is requested."""
        nonlocal child_index
        task = {"parent1": parent1, "parent2": parent2, "child_index": child_index}
        if seed is not None:
            task["seed"] = derive_seed(seed, 1, generation, child_index)
        child_index += 1
        return task

    log.info(
        f"Sampling new population of size {population_size} with {size - 1} MPI workers."
    )

    # 1) Pre-fill each worker with one task (if any remain)
    for worker_rank in range(1, size):
        if tasks_to_submit > 0:
            parent1 = random.choice(survivors)
            parent2 = random.choice(survivors)
            task = _make_task(parent1, parent2)
            comm.send(task, dest=worker_rank, tag=2)
            tasks_to_submit -= 1
        else:
            # No more tasks to send; break early
            break

    # 2) While we haven't received all children:
    while tasks_completed < individuals_to_generate:
        status = MPI.Status()
        # Receive results from any worker
        result = comm.recv(source=MPI.ANY_SOURCE, tag=2, status=status)
        worker_rank = status.Get_source()

        # Process the result (the mutated child)
        child_mutated = result["output"]["result"]
        idx = result["output"].get("task", {}).get("child_index")
        if seed is None or idx is None or not (0 <= idx < len(children)):
            new_population.append(copy.deepcopy(child_mutated))
        else:
            children[idx] = copy.deepcopy(child_mutated)
        tasks_completed += 1

        if tasks_completed % log_every == 0:
            elapsed = time.time() - t_start
            rate = tasks_completed / elapsed if elapsed > 0 else float("inf")
            remaining = individuals_to_generate - tasks_completed
            eta = remaining / rate if rate > 0 else float("inf")
            log.info(
                f"Recombination: {tasks_completed}/{individuals_to_generate} "
                f"({tasks_completed/individuals_to_generate:.0%}) "
                f"in {elapsed:.0f}s — ETA {eta:.0f}s"
            )

        # If more tasks remain, send the next one to this now-free worker
        if tasks_to_submit > 0:
            parent1 = random.choice(survivors)
            parent2 = random.choice(survivors)
            task = _make_task(parent1, parent2)
            comm.send(task, dest=worker_rank, tag=2)
            tasks_to_submit -= 1

    elapsed = time.time() - t_start
    placed = [c for c in children if c is not None]
    if placed:
        if len(placed) != len(children):
            log.warning(
                f"Canonical child placement: {len(placed)} of {len(children)} slots filled; "
                "the rest arrived without an index and were appended"
            )
        new_population.extend(placed)

    log.info(f"Recombination done: {tasks_completed} individuals in {elapsed:.1f}s")
    # The new population is now ready
    return new_population


# Assumed available in your module
# - Timer
# - get_output_dir() -> str | Path
# - sample_initial_population(init_num_constraints, population_size, sampler) -> List[Any]
# - mpi_evaluate_fitness(cfg, best_fitness, best_individual, comm, fitness_cache, gen_start, generation, num_workers, population) -> Tuple[float, Any, List[Dict]]
# - mpi_recombine_and_mutate(cfg, survivors, population_size) -> List[Any]


def reorder_to_population(results, population):
    """Map results (in worker-completion order) back onto the population's order.

    Keyed by signature, consuming duplicates in order. Returns the input unchanged if the
    mapping does not cover every result, so a mismatch degrades to the old behaviour rather
    than silently dropping an individual.
    """
    buckets: Dict[str, list] = {}
    for r in results:
        buckets.setdefault(r["individual"].signature(), []).append(r)

    ordered = []
    for ind in population:
        bucket = buckets.get(ind.signature())
        if not bucket:
            log.warning("Canonical ordering: no result for an individual; keeping arrival order")
            return results
        ordered.append(bucket.pop(0) if len(bucket) > 1 else bucket[0])

    if len(ordered) != len(results):
        log.warning(
            f"Canonical ordering: {len(ordered)} ordered vs {len(results)} results; "
            "keeping arrival order"
        )
        return results
    return ordered


def mpi_evaluate_fitness(
    best_fitness,
    best_individual,
    comm,
    fitness_cache,
    gen_start,
    generation,
    num_workers,
    population,
    log_every=10
):
    """ """
    # Evaluate fitness in parallel
    num_tasks = len(population)
    active_workers = 0
    next_task_index = 0
    results = []
    cache_hit_counter = 0
    error_counter = 0

    # best_performance = 0  # TODO

    # Send 1 initial task to each worker (if enough tasks)
    for worker_id in range(1, num_workers):
        while next_task_index < num_tasks:
            r = fitness_cache.get(population[next_task_index])
            if r:
                results.append(r)
                next_task_index += 1
                cache_hit_counter += 1
            else:
                comm.send(population[next_task_index], dest=worker_id, tag=0)
                next_task_index += 1
                active_workers += 1
                break
        # else:
        #     active_workers -= 1

    # Collect results and keep distributing until tasks are done
    while active_workers > 0:
        log.debug(f"Waiting for remaining {active_workers} workers")
        # Receive result from a worker
        result = comm.recv(source=MPI.ANY_SOURCE, tag=0)
        worker_id = result["worker_id"]
        active_workers -= 1

        output = result["output"]
        if output["fitness"] == -1:
            error_counter += 1

        fitness_cache[output["individual"].signature()] = output

        if not best_fitness or output["fitness"] > best_fitness:
            best_fitness = output["fitness"]
            # best_individual = output["individual"].copy()
            # best_performance = output["result"]["performance"]

        results.append(output)

        if len(results) % log_every == 0:
            try:
                log.info(
                    f"Epoch {generation:03d} Finished {len(results):05d}/{len(population):05d} {len(results) / len(population):.2%} in {time.time() - gen_start:.1f}s [Fitness: {best_fitness:.5f}] cached: {len(fitness_cache)} hit: {cache_hit_counter} err: {error_counter}"
                )
            except Exception as e:
                log.warning("Formatting error")

        # If there are still tasks left, send next task
        while next_task_index < num_tasks:
            r = fitness_cache.get(population[next_task_index].signature())
            if r:
                results.append(r)
                next_task_index += 1
                cache_hit_counter += 1
            else:
                comm.send(population[next_task_index], dest=worker_id, tag=0)
                next_task_index += 1
                active_workers += 1
                break
        # else:
        #     active_workers -= 1
    return best_fitness, best_individual, results



@dataclass
class Checkpoint:
    population: List[Any]
    generation: Optional[int]
    best_individual: Optional[Any] = None
    best_fitness: Optional[float] = None
    fitness_cache: Optional[Dict[str, float]] = None


class EvolutionarySearch:
    """
    Simple evolutionary search with parallel fitness evaluation and caching.
    Tracks per-generation population stats in CSV files and persists state as pickles.
    """

    def __init__(
        self, n_generations, population_size, seed, selector: Selector, sampler: Sampler, output_dir: Optional[Path] = None,
        deterministic_rng: bool = False,
    ):
        self.population_size = population_size
        self.seed = seed
        self.deterministic_rng = deterministic_rng
        self.n_generations = n_generations

        self.selector = selector
        self.sampler = sampler

        self.comm = MPI.COMM_WORLD
        self.num_workers = self.comm.Get_size()

        self.output_dir = Path(output_dir or get_output_dir())
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.fitness_cache: Dict[str, float] = {}
        self.best_individual: Optional[Individual] = None
        self.best_fitness: float = -math.inf
        self.population: List[Individual] = []
        self.generation: int = 0

    # ---------- Persistence ----------

    def _checkpoint_path(self, generation: Optional[int]) -> Path:
        if generation is None:
            return self.output_dir / "state-initial-population.pkl"
        return self.output_dir / f"state-{generation:05d}.pkl"

    def _stats_path(self, generation: int) -> Path:
        return self.output_dir / f"stats-{generation:05d}.csv"

    def save_state(self, generation: Optional[int]) -> None:
        """Persist minimal state. Do not serialize the cache by default to avoid blow-up."""
        payload = {
            "population": self.population,
            "best_individual": self.best_individual,
            "best_fitness": self.best_fitness,
            "generation": generation,
            # "fitness_cache": self.fitness_cache,  # optional, large
        }
        path = self._checkpoint_path(generation)
        log.info(f"Saving state to {path}")
        with Timer("Saving state as Pickle"):
            with path.open("wb") as f:
                pickle.dump(payload, f)

    @staticmethod
    def _load_pickle(path: Path) -> Dict[str, Any]:
        with path.open("rb") as f:
            return pickle.load(f)

    def load(self, resume_from: Path) -> None:
        """Load checkpoint and initialize search state."""
        ckpt = self._load_pickle(Path(resume_from))

        # Defensive key access
        self.population = ckpt.get("population", [])
        self.best_individual = ckpt.get("best_individual", None)
        self.best_fitness = ckpt.get("best_fitness", -math.inf)

        # Only adopt cache if present
        if "fitness_cache" in ckpt and isinstance(ckpt["fitness_cache"], dict):
            self.fitness_cache = ckpt["fitness_cache"]

        prev_gen = ckpt.get("generation", None)
        self.generation = 0 if prev_gen is None else int(prev_gen) + 1

        log.info(
            f"Resumed: gen={self.generation} "
            f"pop={len(self.population)} "
            f"best_fitness={self.best_fitness if self.best_fitness is not None else 'None'}"
        )

    # ---------- Initialization ----------

    def initialize(self) -> None:
        """Fresh run initialization: sample initial population and save state."""
        self.population = mpi_sample_initial_population(
            self.population_size,
            self.comm,
            self.num_workers,
            self.seed,
            deterministic_rng=self.deterministic_rng,
        )

        self.best_individual = None
        self.best_fitness = -math.inf
        self.generation = 0

        log.info("Initialized new population")
        with Timer("Saving state to Pickle after sampling initial population"):
            self.save_state(generation=None)

    # ---------- One generation ----------

    def evaluate(
        self, generation: int
    ) -> Tuple[List[Dict[str, Any]], List[Any], List[float], List[Any]]:
        gen_start = time.time()
        with Timer("Evaluating Fitness"):
            best_fitness, best_individual, results = mpi_evaluate_fitness(
                self.best_fitness,
                self.best_individual,
                self.comm,
                self.fitness_cache,
                gen_start,
                generation,
                self.num_workers,
                self.population,
                log_every=10 # TODO
            )

        # Update global bests
        self.best_fitness = best_fitness
        self.best_individual = best_individual

        if self.deterministic_rng:
            results = reorder_to_population(results, self.population)

        population = [r["individual"] for r in results]
        fitnesses = [r["fitness"] for r in results]
        worker_outs = [r["result"] for r in results]

        # Stats rows
        stats_records: List[Dict[str, Any]] = []
        for i, (fit, res) in enumerate(zip(fitnesses, worker_outs)):
            entry = {
                "generation": generation,
                "individual_idx": i,
                "fitness": fit,
                "signature": population[i].signature(),
            }

            if hasattr(population[i], "__len__"):
                entry["size"] = len(population[i])

            entry.update(res)
            stats_records.append(entry)

        return stats_records, population, fitnesses, worker_outs

    def select(self, population: List[Individual], worker_outs: List[dict]) -> List[Individual]:
        with Timer("Selecting Survivors"):
            survivors = self.selector.select(population, worker_outs)
            log.info(f"Survivors: {len(survivors)}")
        return survivors

    def vary(self, survivors: List[Individual], generation: int = 0) -> List[Individual]:
        with Timer("Sampling new population"):
            new_population = mpi_recombine_and_mutate(
                survivors,
                self.population_size,
                log_every=10,
                seed=self.seed if self.deterministic_rng else None,
                generation=generation,
            )
        return new_population

    def write_stats(self, generation: int, stats_records: List[Dict[str, Any]]) -> None:
        path = self._stats_path(generation)
        log.info(f"Saving stats to {path}")
        with Timer("Saving stats as CSV"):
            pd.DataFrame(stats_records).to_csv(path, index=False)

    # ---------- Main loop ----------

    def run(
        self, resume_from: Optional[str] = None
    ) -> Tuple[Optional[Any], Optional[float]]:
        if resume_from:
            self.load(Path(resume_from))
        else:
            self.initialize()

        log.info("Starting search")

        for g in range(self.generation, self.n_generations):
            log.info(f"=== Generation {g} ===")
            log.info(f"=== Population {len(self.population)} ===")

            stats_records, evaluated_pop, _, worker_outs = self.evaluate(g)

            survivors = self.select(evaluated_pop, worker_outs)
            self.population = self.vary(survivors, g)

            self.write_stats(g, stats_records)
            self.save_state(generation=g)

            #
            self.sampler.generation += 1

        return self.best_individual, self.best_fitness


class Fitness(ABC):
    @abstractmethod
    def fitness(self, individual: Individual) -> Dict:
        """
        Should return a dict with the key "fitness"
        """
        pass
