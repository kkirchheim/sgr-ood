import random
import logging

from evo import MutationOperator
from .individual import ConstraintSet


log = logging.getLogger(__name__)

class DefaultMutation(MutationOperator):
    """
    Mutates an individual by possibly removing, adding, or replacing
    one constraint (string). Only triggers with some probability (mutation_rate).
    """

    def __init__(
        self,
        unary_predicates,
        binary_predicates,
        category_value_map,
        operators,
        sampler,
        max_depth=2,
        mutation_rate=0.3,
        options=None,
    ):
        self.unary_predicates = unary_predicates
        self.binary_predicates = binary_predicates
        self.category_value_map = category_value_map
        self.sampler = sampler

        self.max_depth = max_depth
        self.mutation_rate = mutation_rate
        self.operators = operators
        self.options = options if options else ["add", "remove", "replace"]

    def mutate(self, individual: ConstraintSet) -> ConstraintSet:
        new_ind = individual.copy()
        if random.random() < self.mutation_rate:
            options = self.options[:]

            if len(individual.constraints) == 1:
                if "remove" in options:
                    options.remove("remove")
                if "remove" in options:
                    options.remove("replace")

            if len(options) == 0:
                log.warning(f"No options left for mutation.")
                return individual

            choice = random.choice(options)

            if choice == "remove" and len(new_ind) > 1:
                idx = random.randrange(len(new_ind))
                new_ind.remove_constraint(idx)  # keeps the signature in sync (was: del)
                return new_ind

            elif choice == "add":
                new_constraint = self.sampler.sample_conditional_constraint(new_ind)
                if not new_ind.has_constraint(new_constraint):
                    new_ind.add_constraint(new_constraint)

                return new_ind

            elif choice == "replace" and len(new_ind) > 0:
                return self.replace_constraint(new_ind)

        return new_ind

    def replace_constraint(self, new_ind):
        idx = random.randrange(len(new_ind))
        new_constraint = self.sampler.sample_conditional_constraint(new_ind)
        new_ind.remove_constraint(idx)  # keeps the signature in sync (was: del)
        if not new_ind.has_constraint(new_constraint):
            new_ind.add_constraint(new_constraint)

        return new_ind
