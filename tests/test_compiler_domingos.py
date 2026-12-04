"""Compiled constraints against a brute-force construction of Richardson & Domingos
(2006), Sec. 4, Table 2: convert the formula to CNF with every existential replaced by
the disjunction of its groundings over the present objects, enumerate the clauses
explicitly, ground each clause over its own variables, and divide the formula's weight
equally among the clauses, i.e. n_F = (1/m) * sum_j #true groundings of clause j.
This is the opt-in path compile(..., grounding="clausal"); the default is the formula-level
count (tests/test_compiler_default.py)."""

import itertools
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from compiler import BinOp, ConstraintCompiler, Pred, QNode  # noqa: E402

CHANNEL_MAP = {"label": 0, "rel": 1, "color": 2}
CATEGORY_VALUE_MAP = {
    "label": {"a_bird": 0, "an_eye": 1, "a_wing": 2},
    "rel": {"inside": 0, "left": 1, "none": 2},
    "color": {"red": 0, "grey": 1},
}


def _atom(pred, U, b, args):
    # repo convention: R(x,y) is stored at U[..., y, x]
    i, j = (args[0], args[0]) if len(args) == 1 else (args[1], args[0])
    value = U[b, CHANNEL_MAP[pred.name], i, j].item()
    if pred.const is None:
        return value != 0
    target = CATEGORY_VALUE_MAP[pred.name][pred.const]
    return (value == target) if pred.op == "==" else (value != target)


class _Counter:
    def __init__(self):
        self.n = 0

    def fresh(self):
        self.n += 1
        return f"u{self.n}"


def _expand(node, positive, env, objs, ctr):
    """NNF with existentials expanded over objs. env maps a formula variable to
    ("obj", index) or ("var", universal-id). Returns a tree of ("and"|"or", [kids])
    and ("lit", pred, positive, binding)."""
    if hasattr(node, "children") and not isinstance(node, (Pred, BinOp, QNode)):
        return _expand(node.children[0], positive, env, objs, ctr)
    if isinstance(node, Pred):
        return ("lit", node, positive, tuple(env[v] for v in node.vars))
    if isinstance(node, BinOp):
        if node.op == "->":
            left = _expand(node.left, not positive, env, objs, ctr)
            right = _expand(node.right, positive, env, objs, ctr)
            return ("or" if positive else "and", [left, right])
        left = _expand(node.left, positive, env, objs, ctr)
        right = _expand(node.right, positive, env, objs, ctr)
        conj = (node.op == "and") == positive
        return ("and" if conj else "or", [left, right])
    if isinstance(node, QNode):
        if (node.qtype == "forall") == positive:
            # universal: a fresh variable, grounded later per clause
            return _expand(node.body, positive, {**env, node.var: ("var", ctr.fresh())}, objs, ctr)
        # existential: disjunction of its groundings
        return ("or", [_expand(node.body, positive, {**env, node.var: ("obj", o)}, objs, ctr) for o in objs])
    raise ValueError(node)


def _clauses(t):
    if t[0] == "lit":
        return [[t]]
    parts = [_clauses(k) for k in t[1]]
    if t[0] == "and":
        return [c for p in parts for c in p]
    out = [[]]
    for p in parts:
        out = [c + d for c in out for d in p]
    return out


def _free(node, bound=frozenset()):
    if isinstance(node, Pred):
        return {v for v in node.vars if v not in bound}
    if isinstance(node, BinOp):
        return _free(node.left, bound) | _free(node.right, bound)
    if isinstance(node, QNode):
        return _free(node.body, bound | {node.var})
    return _free(node.children[0], bound)


def reference(ast, U, present, b):
    objs = [o for o in range(present.shape[1]) if present[b, o]]
    for v in sorted(_free(ast)):
        ast = QNode("forall", v, ast)
    clauses = _clauses(_expand(ast, True, {}, objs, _Counter()))
    total = 0
    for clause in clauses:
        uvars = sorted({x[1] for lit in clause for x in lit[3] if x[0] == "var"})
        for combo in itertools.product(objs, repeat=len(uvars)):
            g = dict(zip(uvars, combo))
            args = lambda lit: [g[x[1]] if x[0] == "var" else x[1] for x in lit[3]]  # noqa: E731
            if any(_atom(lit[1], U, b, args(lit)) == lit[2] for lit in clause):
                total += 1
    return total / len(clauses)


FORMULAS = [
    "exists x label(x) = an_eye",
    "exists x (label(x) = a_bird and color(x) = grey)",
    "exists x exists y rel(x,y) = inside",
    "forall x label(x) = a_bird",
    "forall x forall y rel(x,y) = inside",
    "forall x (label(x) = a_bird and color(x) = grey)",
    "forall x label(x) = a_bird -> exists y (rel(y,x) = inside and label(y) = an_eye)",
    "forall x label(x) = a_bird -> exists y rel(x,y) = left",
    "forall x label(x) = a_bird -> (color(x) = red and color(x) != grey)",
    "forall x forall y (label(x) = an_eye and label(y) = a_bird) -> rel(x,y) = inside",
    "exists x label(x) = a_wing or exists x label(x) = an_eye",
    "exists x (label(x) = a_bird and forall y (label(y) = an_eye -> rel(y,x) = inside))",
    "forall x (exists y rel(x,y) = inside) -> label(x) = an_eye",
    "forall x exists x label(x) = a_bird",
    "forall x rel(x,x) = none",
    "forall x label(x) = a_bird -> forall y rel(x,y) = left",
    "forall x label(x) = a_bird -> (exists y label(y) = an_eye and forall z rel(z,x) = none)",
    "forall x label(x) = a_bird -> (exists y forall z rel(y,z) = inside)",
    "exists x forall y rel(x,y) = inside",
    "(exists x label(x) = a_bird) -> exists y label(y) = an_eye",
    "(forall x label(x) = a_bird) -> exists y label(y) = an_eye",
    "forall x label(x) = a_wing -> forall x label(x) = a_bird",
    "exists x forall y rel(y,x) = none or label(x) = a_bird",
    "(forall x label(x) = a_bird) and exists y color(y) = red",
    "exists x (label(x) = a_bird and color(x) = red and exists y (rel(x,y) = left and label(y) = an_eye))",
    "label(x) = a_bird -> color(x) = grey",
]


@pytest.fixture(scope="module")
def compiler():
    return ConstraintCompiler(CHANNEL_MAP, CATEGORY_VALUE_MAP)


@pytest.mark.parametrize("formula", FORMULAS)
def test_matches_table2_construction(compiler, formula):
    gen = torch.Generator().manual_seed(0)
    B, O = 48, 3
    U = torch.randint(0, 3, (B, len(CHANNEL_MAP), O, O), generator=gen)
    present = torch.rand(B, O, generator=gen) < 0.75
    present[0] = False  # empty scene
    present[1] = True

    scope = {"torch": torch}
    exec(compiler.compile(formula, name="f", grounding="clausal"), scope)
    out = scope["f"](U, present)
    assert out.shape == (B, 1)

    ast = compiler.parser.parse(formula)
    expected = torch.tensor([[reference(ast, U, present, b)] for b in range(B)], dtype=torch.double)
    torch.testing.assert_close(out, expected)


def test_conjunction_gets_partial_credit(compiler):
    # forall x (P(x) and Q(x)), one object with P true, Q false: clauses P(x), Q(x),
    # weight w/2 each, one true grounding -> n = 1/2
    U = torch.full((1, len(CHANNEL_MAP), 1, 1), 2)
    U[0, CHANNEL_MAP["label"], 0, 0] = 0
    U[0, CHANNEL_MAP["color"], 0, 0] = 0
    present = torch.ones(1, 1, dtype=torch.bool)
    scope = {"torch": torch}
    exec(compiler.compile("forall x (label(x) = a_bird and color(x) = grey)", name="f", grounding="clausal"), scope)
    assert scope["f"](U, present).item() == 0.5


def test_keeps_the_argument_convention(compiler):
    # obj0 is an a_bird, obj1 an an_eye, only U[..., rel, 0, 1] = inside (single clauses)
    U = torch.full((1, len(CHANNEL_MAP), 2, 2), 2)
    U[0, CHANNEL_MAP["label"], 0, 0] = 0
    U[0, CHANNEL_MAP["label"], 1, 1] = 1
    U[0, CHANNEL_MAP["rel"], 0, 1] = 0
    present = torch.ones(1, 2, dtype=torch.bool)
    scope = {"torch": torch}
    for formula, expected in [
        ("forall x forall y (label(x) = a_bird and label(y) = an_eye) -> rel(x,y) = inside", 3.0),
        ("forall x forall y (label(x) = an_eye and label(y) = a_bird) -> rel(x,y) = inside", 4.0),
    ]:
        exec(compiler.compile(formula, name="f", grounding="clausal"), scope)
        assert scope["f"](U, present).item() == expected


def test_large_scene_is_finite(compiler):
    # 20 objects: 3^20 clauses for a three-literal existential; must stay finite and in [0, 1]
    gen = torch.Generator().manual_seed(3)
    U = torch.randint(0, 3, (4, len(CHANNEL_MAP), 20, 20), generator=gen)
    present = torch.ones(4, 20, dtype=torch.bool)
    scope = {"torch": torch}
    exec(compiler.compile("exists x exists y (label(x) = a_bird and color(x) = red and rel(x,y) = left)",
                          name="f", grounding="clausal"), scope)
    out = scope["f"](U, present)
    assert torch.isfinite(out).all() and (out >= 0).all() and (out <= 1 + 1e-9).all()
