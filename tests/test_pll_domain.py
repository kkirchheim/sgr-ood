"""Pseudo-likelihood atoms (shared.build_domain / pll_atoms, mln.loss).

pseudo (default): domain in channel order, relation channels (cfg.relations) flipped over
object pairs. pseudo-legacy (sgr-ood): domain in category_value_map key order, a channel counts as
binary iff it has <= 2 values -- so rel_position (4 values) was never flipped on pairs, and
on CUB-200 color / pattern / rel_position / containment got each other's ranges."""

import itertools
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from compiler import ConstraintCompiler  # noqa: E402
from mln import MLN  # noqa: E402
from shared import build_domain, pll_atoms, pll_counts, pll_from_counts  # noqa: E402

# CUB-200's layout: map key order != channel order
CVM = {
    "label": {"a": 0, "b": 1, "c": 2},
    "size": {"small": 0, "medium": 1, "large": 2},
    "rel_position": {"below": 0, "above": 1, "left": 2, "right": 3},
    "containment": {"outside": 0, "inside": 1},
    "color": {c: n for n, c in enumerate("rgbkwy")},
}
ATTRS, RELS = ["label", "size", "color"], ["rel_position", "containment"]


def test_typed_domain_follows_channel_order():
    d = build_domain(CVM, ATTRS, RELS)
    assert [len(r) for r in d] == [3, 3, 6, 4, 2]
    assert d.binary_channels == frozenset({3, 4})


def test_legacy_domain_is_key_order():
    d = build_domain(CVM, ATTRS, RELS, loss="pseudo-legacy")
    assert [len(r) for r in d] == [3, 3, 4, 2, 6]  # color gets rel_position's range, ...
    assert d.binary_channels is None
    with pytest.raises(ValueError):
        build_domain(CVM, ATTRS, RELS, loss="nope")


def test_atoms():
    sizes = [3, 3, 6, 4, 2]
    typed = pll_atoms(sizes, 3, frozenset({3, 4}))
    assert typed[0] == [(0, 0), (1, 1), (2, 2)]
    assert typed[3] == typed[4] == [(i, j) for i in range(3) for j in range(3) if i != j]
    legacy = pll_atoms(sizes, 3)
    assert legacy[3] == [(0, 0), (1, 1), (2, 2)]  # rel_position: diagonal only
    assert legacy[4] == [(i, j) for i in range(3) for j in range(3)]  # containment incl. diagonal


def brute_force_pll(w, f, U, present, domain, atoms):
    """sum over atoms of present objects of log P(observed value | rest of the scene)"""
    total = 0.0
    for c, cells in enumerate(atoms):
        for i, j in cells:
            if not (present[0, i] and present[0, j]):
                continue
            energies = []
            for k in domain[c]:
                V = U.clone()
                V[0, c, i, j] = k
                energies.append(w * f(V, present).double().item())
            e = torch.tensor(energies, dtype=torch.double)
            # a value outside the channel's range (legacy key order on CUB-200) is counted as
            # value 0 by pll_counts (argmax over an all-false row); mirror that here
            v = int(U[0, c, i, j])
            obs = list(domain[c]).index(v) if v in domain[c] else 0
            total += (e[obs] - torch.logsumexp(e, 0)).item()
    return total


def test_relational_constraint_enters_the_pll_on_pairs():
    channels = ATTRS + RELS
    cc = ConstraintCompiler({k: n for n, k in enumerate(channels)}, CVM)
    scope = {"torch": torch}
    exec(cc.compile("forall x forall y (label(x) = a and label(y) = b -> rel_position(x,y) = left)", name="f"), scope)
    f = scope["f"]
    O = 3
    U = torch.zeros(1, len(channels), O, O)
    for o, (lab, col) in enumerate([(0, 1), (1, 2), (1, 5)]):
        U[0, 0, o, o], U[0, 2, o, o] = lab, col
    for x, y in itertools.permutations(range(O), 2):
        U[0, 3, y, x] = 2 if (x, y) == (0, 1) else 1
    present = torch.ones(1, O, dtype=torch.bool)
    for loss in ("pseudo", "pseudo-legacy"):
        domain = build_domain(CVM, ATTRS, RELS, loss=loss)
        mln = MLN(constraints=[f], domain=domain)
        mln.w.data[:] = 0.7
        atoms = pll_atoms([len(r) for r in domain], O, domain.binary_channels)
        dts = [torch.tensor(r, dtype=U.dtype) for r in domain]
        got = pll_from_counts(mln.w, pll_counts(mln, U, present, dts, atoms)).item()
        assert got == pytest.approx(brute_force_pll(0.7, f, U, present, domain, atoms))
    # pseudo: the rel_position atoms of object pairs are flipped; pseudo-legacy: never
    typed = pll_atoms([len(r) for r in build_domain(CVM, ATTRS, RELS)], O, frozenset({3, 4}))
    assert (1, 0) in typed[3] and (1, 0) not in pll_atoms([3, 3, 4, 2, 6], O)[2]
