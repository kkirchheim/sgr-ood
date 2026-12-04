from typing import List
import copy
from evo import Individual
import logging

log = logging.getLogger(__name__)

class ConstraintSet(Individual):
    """
    Encapsulates a candidate solution: a set of constraint strings.
    """

    def __init__(self, constraints=None):
        """
        constraints: List[str], each a textual representation of a constraint
        """
        self.constraints: List[str] = []

        constraints = constraints or []

        self._sig = None

        for constraint in constraints:
            # if not isinstance(constraint, Node):
            #     raise ValueError(f"constraint {constraint} is not a Node")
            # else:
            #     self.constraints.append(constraint)
            self.add_constraint(constraint)

        self._update_sig()

    def _update_sig(self):
        sorted_strs = sorted([str(s) for s in self.constraints])
        self._sig = ";".join(sorted_strs)

    def copy(self) -> "Individual":
        return copy.deepcopy(self)

    def has_constraint(self, root) -> bool:
        for c in self.constraints:
            if str(c) == str(root):
                return True

        return False

    def add_constraint(self, root) -> bool:
        if root is None or root == "None":
            log.warning(f"tried to add none constraint")
            return False

        if self.has_constraint(root):
            log.debug(f"constraint {root} already added")
            return False

        self.constraints.append(root)
        self._update_sig()
        return True

    def remove_constraint(self, idx: int):
        """Remove and return the constraint at position idx."""
        removed = self.constraints.pop(idx)
        self._update_sig()
        return removed

    def __len__(self):
        return len(self.constraints)

    def __repr__(self):
        return f"Individual<{self.signature()}>"

    def signature(self) -> str:
        """
        Create a *canonical* representation of the constraint set.
        We can just sort the strings and join them.

        Recomputed from self.constraints on every call (2026-11-04): a cached signature went stale
        whenever code edited self.constraints directly (the remove/replace mutations did), and the
        stats files, extract-best-kb.py and the fitness cache all trust it. Also correct for
        individuals unpickled from runs made before the fix.
        """
        self._update_sig()
        return self._sig
