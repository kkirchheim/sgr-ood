"""An individual's signature always names exactly its constraints (2026-11-04).

Until 2026-11-04 `DefaultMutation` removed constraints with `del new_ind.constraints[idx]`
(the remove mutation and replace_constraint), which left `ConstraintSet._sig` naming the deleted
constraint. stats-*.csv then wrote that stale signature, extract-best-kb.py built KBs from it, and
the fitness cache (keyed by signature) could hand an individual another set's fitness.
"""

import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
try:  # myevo/sampler.py imports openai at module level; these tests never call the LLM sampler
    import openai  # noqa: F401
except ImportError:
    import importlib.machinery
    import types

    _stub = types.ModuleType("openai")
    _stub.__spec__ = importlib.machinery.ModuleSpec("openai", None)  # find_spec() probes it
    _stub.OpenAI = None
    sys.modules["openai"] = _stub
from myevo.crossover import RandomSubsetCrossover, SimpleCrossover  # noqa: E402
from myevo.individual import ConstraintSet  # noqa: E402
from myevo.mutation import DefaultMutation  # noqa: E402

POOL = [f"exists x (label(x) = c{i})" for i in range(12)]


def canonical(ind: ConstraintSet) -> str:
    return ";".join(sorted(str(c) for c in ind.constraints))


class FakeSampler:
    """Proposes constraints from POOL; duplicates of existing constraints happen on purpose."""

    def __init__(self, rng: random.Random, proposals=None):
        self.rng = rng
        self.proposals = list(proposals) if proposals is not None else None

    def sample_conditional_constraint(self, individual):
        if self.proposals:
            return self.proposals.pop(0)
        return self.rng.choice(POOL)


def mutation(options, sampler) -> DefaultMutation:
    return DefaultMutation(None, None, None, None, sampler, mutation_rate=1.0, options=options)


def test_remove_updates_signature():
    random.seed(0)
    parent = ConstraintSet(POOL[:3])
    child = mutation(["remove"], FakeSampler(random.Random(0))).mutate(parent)
    assert len(child) == 2
    assert child.signature() == canonical(child)
    assert parent.signature() == canonical(parent) and len(parent) == 3


def test_replace_updates_signature():
    random.seed(0)
    parent = ConstraintSet(POOL[:3])
    child = mutation(["replace"], FakeSampler(random.Random(0), [POOL[7]])).mutate(parent)
    assert len(child) == 3 and POOL[7] in child.constraints
    assert child.signature() == canonical(child)


def test_replace_with_duplicate_shrinks_and_updates_signature():
    # the proposal duplicates a constraint that stays, so replace only deletes
    random.seed(1)
    parent = ConstraintSet(POOL[:3])
    sampler = FakeSampler(random.Random(0))
    m = mutation(["replace"], sampler)
    for _ in range(20):
        idx_state = random.getstate()
        idx = random.randrange(3)
        random.setstate(idx_state)
        sampler.proposals = [POOL[(idx + 1) % 3]]
        child = m.mutate(parent)
        assert child.signature() == canonical(child)
        if len(child) == 2:
            return
    pytest.fail("no duplicate replacement happened")


def test_add_updates_signature():
    random.seed(0)
    parent = ConstraintSet(POOL[:2])
    child = mutation(["add"], FakeSampler(random.Random(0), [POOL[5]])).mutate(parent)
    assert len(child) == 3 and child.signature() == canonical(child)


@pytest.mark.parametrize("seed", range(30))
def test_random_operator_sequences(seed):
    random.seed(seed)
    rng = random.Random(seed)
    m = mutation(["add", "remove", "replace"], FakeSampler(rng))
    crossovers = [SimpleCrossover(), RandomSubsetCrossover()]
    pop = [ConstraintSet(rng.sample(POOL, rng.randint(1, 5))) for _ in range(6)]
    for _ in range(60):
        if rng.random() < 0.5:
            i = rng.randrange(len(pop))
            pop[i] = m.mutate(pop[i])
        else:
            a, b = rng.sample(range(len(pop)), 2)
            pop[a] = rng.choice(crossovers).crossover(pop[a], pop[b])
        for ind in pop:
            assert ind.signature() == canonical(ind)


def test_direct_list_edit_cannot_go_stale():
    # code outside the operators that edits .constraints directly still gets a true signature
    ind = ConstraintSet(POOL[:3])
    del ind.constraints[0]
    assert ind.signature() == canonical(ind)
    ind.constraints = list(set(ind.constraints))
    assert ind.signature() == canonical(ind)
