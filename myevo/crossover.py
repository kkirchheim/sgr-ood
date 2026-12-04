import copy
import random

from evo import CrossoverOperator
from .individual import ConstraintSet


class SimpleCrossover(CrossoverOperator):
    """
    Joins half the parent's constraints with half the other's,
    ensuring we take at least 1 constraint from each.
    """

    def crossover(self, parent1: ConstraintSet, parent2: ConstraintSet) -> ConstraintSet:
        c1 = parent1.copy()
        c2 = parent2.copy()
        random.shuffle(c1.constraints)
        random.shuffle(c2.constraints)

        # Take at least 1 from each
        half1_count = max(1, len(c1) // 2)
        half2_count = max(1, len(c2) // 2)

        half1 = c1.constraints[:half1_count]
        half2 = c2.constraints[:half2_count]

        # NOTE: prevent duplicates
        constraints = list(set(half1 + half2))

        return ConstraintSet(constraints)


class RandomSubsetCrossover(CrossoverOperator):
    """
    Takes random subsets from each parent to form a child.
    """

    def __init__(self, prevent_empty=True):
        self.prevent_empty = prevent_empty

    def crossover(self, parent1: ConstraintSet, parent2: ConstraintSet) -> ConstraintSet:
        child = ConstraintSet()
        for constraint in parent1.constraints:
            if random.random() < 0.5:
                child.add_constraint(copy.deepcopy(constraint))
        for constraint in parent2.constraints:
            if random.random() < 0.5:
                child.add_constraint(copy.deepcopy(constraint))

        if self.prevent_empty and len(child.constraints) == 0:
            # if empty, we just add one constraint
            child.add_constraint(
                copy.deepcopy(random.choice(parent1.constraints + parent2.constraints))
            )

        # NOTE: prevent duplicates
        child.constraints = list(set(child.constraints))
        return child
