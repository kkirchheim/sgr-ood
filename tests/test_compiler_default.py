"""The statistics compile() can produce (compiler.GROUNDINGS):
  leading   (default) true groundings of the whole formula, Richardson & Domingos (2006)
            Definition 4.1 / Eq. (3); the leading `forall` chain is grounded, every other
            quantifier is evaluated over the present objects (an existential as the
            disjunction of its groundings, footnote 1)
  prenex    the same, grounding every prenex-universal variable outside an existential's scope
  clausal   the clause-level count of the paper's Table 2 (test_compiler_domingos.py, tests/review/)
  counting  the original sgr-ood compiler (compiler_counting.py, byte-identical)"""

import hashlib
import itertools
import os
import sys

import pytest
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from compiler import GROUNDINGS, ConstraintCompiler  # noqa: E402

CHANNEL_MAP = {"label": 0, "color": 1, "rel": 2}
CATEGORY_VALUE_MAP = {
    "label": {"a_bird": 0, "an_eye": 1, "a_wing": 2},
    "color": {"red": 0, "grey": 1},
    "rel": {"inside": 0, "left": 1, "none": 2},
}
CC = ConstraintCompiler(CHANNEL_MAP, CATEGORY_VALUE_MAP)


def stat(formula, U, present, grounding=None):
    scope = {"torch": torch}
    exec(CC.compile(formula, name="f", grounding=grounding), scope)
    return scope["f"](U, present).squeeze(1).double()


def scene(labels, colors, rels=()):
    """One scene: per-object label and colour values, (x, y, value) relations stored at
    U[..., y, x] (the repository's convention for R(x, y))."""
    O = len(labels)
    U = torch.full((1, 3, O, O), 2, dtype=torch.long)
    for o, (lab, col) in enumerate(zip(labels, colors)):
        U[0, 0, o, o], U[0, 1, o, o] = lab, col
    for x, y, v in rels:
        U[0, 2, y, x] = v
    return U, torch.ones(1, O, dtype=torch.bool)


def random_scenes(O, n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    U = torch.stack([torch.randint(0, 3, (n, O, O), generator=g) for _ in range(3)], 1)
    return U, torch.rand(n, O, generator=g) < 0.8


def test_default_is_leading():
    assert CC.grounding == "leading" and GROUNDINGS == ("leading", "prenex", "clausal", "counting")
    with pytest.raises(ValueError):
        ConstraintCompiler(CHANNEL_MAP, CATEGORY_VALUE_MAP, grounding="nope")


def test_existential_conjunction_is_presence():
    # one red bird among four objects: true, n = 1, whatever the number of objects
    U, P = scene([0, 1, 1, 2], [0, 1, 1, 1])
    assert stat("exists x (label(x) = a_bird and color(x) = red)", U, P).tolist() == [1.0]
    U, P = scene([0, 1, 1, 2], [1, 0, 0, 0])
    assert stat("exists x (label(x) = a_bird and color(x) = red)", U, P).tolist() == [0.0]


def test_universal_conjunction_counts_objects_satisfying_the_whole_formula():
    # Def. 4.1: #{x : bird(x) and red(x)} = 1; the clause level gives (#bird + #red) / 2 = 2
    U, P = scene([0, 0, 1], [0, 1, 0])
    f = "forall x (label(x) = a_bird and color(x) = red)"
    assert stat(f, U, P).tolist() == [1.0]
    assert stat(f, U, P, "prenex").tolist() == [1.0]
    assert stat(f, U, P, "clausal").tolist() == [2.0]


def test_nested_existential_is_evaluated_per_grounding():
    # every bird has some eye inside it: x is grounded, y is a disjunction
    U, P = scene([0, 0, 1], [0, 0, 0], rels=[(0, 2, 0)])
    f = "forall x (label(x) = a_bird -> exists y (label(y) = an_eye and rel(x,y) = inside))"
    assert stat(f, U, P).tolist() == [2.0]  # bird 0 has the eye, bird 1 does not; the eye is no bird


def test_leading_and_prenex_differ_only_off_the_leading_prefix():
    # bird 0 relates to object 1 only; object 1 is no bird
    U, P = scene([0, 1], [0, 0], rels=[(0, 1, 1)])
    f = "forall x (label(x) = a_bird -> forall y rel(x,y) = left)"
    assert stat(f, U, P).tolist() == [1.0]  # leading: objects x; bird 0 fails (rel(0,0) != left)
    assert stat(f, U, P, "prenex").tolist() == [3.0]  # prenex: pairs (x, y); only (0, 0) fails
    # an existential in the antecedent: one sentence (leading) vs a count over x (prenex)
    U, P = scene([0, 1, 1, 1, 1], [1, 1, 1, 1, 1])
    f = "(exists x label(x) = a_bird) -> exists y color(y) = red"
    assert stat(f, U, P).tolist() == [0.0]
    assert stat(f, U, P, "prenex").tolist() == [4.0]


def test_empty_scene():
    U = torch.zeros(1, 3, 3, 3, dtype=torch.long)
    P = torch.zeros(1, 3, dtype=torch.bool)
    assert stat("forall x (label(x) = a_bird -> color(x) = red)", U, P).tolist() == [0.0]  # no groundings
    assert stat("exists x label(x) = a_bird", U, P).tolist() == [0.0]
    f = "(exists x label(x) = a_bird) -> exists y color(y) = red"  # vacuously true sentence
    assert stat(f, U, P).tolist() == [1.0]
    assert stat(f, U, P, "prenex").tolist() == [0.0]


@pytest.mark.parametrize("formula", [
    "forall x (label(x) = a_bird -> color(x) = red)",
    "forall x (label(x) = a_bird -> color(x) = red or color(x) = grey)",
    "exists x label(x) = a_wing",
    "exists x (label(x) = a_wing or color(x) = grey)",
    "forall x (label(x) = a_bird -> exists y rel(x,y) = inside)",
    "forall x forall y (label(x) = an_eye and label(y) = a_bird -> rel(x,y) = inside)",
])
def test_single_clause_formulas_agree_across_leading_prenex_clausal(formula):
    for O in (1, 2, 3, 5):
        U, P = random_scenes(O)
        ref = stat(formula, U, P)
        assert torch.equal(ref, stat(formula, U, P, "prenex"))
        assert torch.equal(ref, stat(formula, U, P, "clausal"))


def test_matches_brute_force_on_small_scenes():
    """forall x (bird(x) -> exists y rel(x,y) = left): count x over present objects."""
    f = "forall x (label(x) = a_bird -> exists y rel(x,y) = left)"
    for labels in itertools.product(range(3), repeat=3):
        for rel_vals in itertools.product((1, 2), repeat=3):
            rels = [(x, (x + 1) % 3, v) for x, v in enumerate(rel_vals)]
            U, P = scene(list(labels), [0, 0, 0], rels)
            want = sum(1 for x in range(3) if labels[x] != 0 or any(
                U[0, 2, y, x].item() == 1 for y in range(3)))
            assert stat(f, U, P).item() == want


def test_counting_is_the_original_compiler():
    # compiler_counting.py is sgr-ood's compiler.py at 570eced, unchanged
    with open(os.path.join(ROOT, "compiler_counting.py"), "rb") as fh:
        assert hashlib.md5(fh.read()).hexdigest() == "07c6ad0880831ae5966c850372daa0b2"
    # every quantifier hoisted, type ignored: an exists counts witnesses
    U, P = scene([0, 0, 1], [0, 1, 0])
    assert stat("exists x label(x) = a_bird", U, P, "counting").tolist() == [2.0]
    assert stat("exists x label(x) = a_bird", U, P).tolist() == [1.0]
    # a purely universal formula is the same under every formula-level reading
    f = "forall x (label(x) = a_bird -> color(x) = red)"
    for O in (1, 3, 5):
        U, P = random_scenes(O)
        assert torch.equal(stat(f, U, P, "counting"), stat(f, U, P))


def test_counting_from_the_constructor():
    cc = ConstraintCompiler(CHANNEL_MAP, CATEGORY_VALUE_MAP, grounding="counting")
    U, P = scene([0, 0, 1], [0, 1, 0])
    scope = {"torch": torch}
    exec(cc.compile("exists x label(x) = a_bird", name="f"), scope)
    assert scope["f"](U, P).squeeze(1).tolist() == [2.0]


def test_extensions_refuse_clausal():
    with pytest.raises(ValueError):
        CC.compile("forall x label(x) = a_bird", name="f", normalize=True, grounding="clausal")
    with pytest.raises(ValueError):
        CC.compile("forall x label(x) = a_bird", name="f", damln=True, grounding="clausal")
