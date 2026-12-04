"""Relation direction from boxes to constraints, and what the LLM is shown (2026-11-03).

A face with the eye above the mouth, and the eye inside the face, is turned into a graph tensor
by shared.create_graph_tensor. Then (1) the compiler evaluates `rel_position(x,y) = v` as "x is v
of y" and `containment(x,y) = inside` as "x lies inside y", and (2) every relational atom that
shared.tensor_to_graph_json prints (the example graphs in the LLM prompt) holds when compiled.
Until 2026-11-03 the renderer printed R(j,k) for cell [j,k], i.e. every relation reversed, and
the prompt notes (since 6a431c2, 2026-07-03) described the reversed reading as well.
"""

import os
import re
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from compiler import ConstraintCompiler  # noqa: E402
from shared import create_graph_tensor, tensor_to_graph_json  # noqa: E402

ATTRIBUTES = ["label"]
RELATIONS = ["rel_position", "containment"]
CVM = {
    "label": {"a_face": 0, "an_eye": 1, "a_mouth": 2},
    "rel_position": {"left": 2, "right": 3, "above": 1, "below": 0},
    "containment": {"inside": 1, "outside": 0},
}
# image coordinates, y grows downwards: the eye's centre is above the mouth's, both inside the face
BOXES = [("a_face", (10, 10, 90, 90)), ("an_eye", (30, 25, 45, 35)), ("a_mouth", (35, 65, 65, 75))]


@pytest.fixture(scope="module")
def graph():
    df = pd.DataFrame([{"frame": 0, "label": CVM["label"][lab], "xmin": b[0], "ymin": b[1], "xmax": b[2],
                        "ymax": b[3]} for lab, b in BOXES])
    g, present = create_graph_tensor(df, [0], ATTRIBUTES, RELATIONS, max_objects=3)
    return g, present


def holds(graph, formula: str) -> bool:
    comp = ConstraintCompiler({k: n for n, k in enumerate(ATTRIBUTES + RELATIONS)}, CVM)
    ns: dict = {}
    exec(comp.compile(formula, name="_c"), {"torch": torch}, ns)
    return bool(next(iter(ns.values()))(*graph).item() > 0)


@pytest.mark.parametrize("formula, expected", [
    ("exists x exists y (label(x) = a_mouth and label(y) = an_eye and rel_position(x,y) = below)", True),
    ("exists x exists y (label(x) = a_mouth and label(y) = an_eye and rel_position(x,y) = above)", False),
    ("exists x exists y (label(x) = an_eye and label(y) = a_mouth and rel_position(x,y) = above)", True),
    ("exists x exists y (label(x) = an_eye and label(y) = a_face and containment(x,y) = inside)", True),
    ("exists x exists y (label(x) = a_face and label(y) = an_eye and containment(x,y) = inside)", False),
])
def test_compiler_reads_x_relative_to_y(graph, formula, expected):
    assert holds(graph, formula) is expected


def test_rendered_atoms_hold_when_compiled(graph):
    g, present = graph
    j = tensor_to_graph_json(g[0], present[0], CVM, node_channels=ATTRIBUTES, edge_channels=RELATIONS)
    label = {n["id"]: n["attrs"]["label"] for n in j["nodes"]}
    assert j["edges"], "no relational atoms rendered"
    for e in j["edges"]:
        # node ids are unique per label in this scene, so the label identifies the object
        f = (f"exists x exists y (label(x) = {label[e['source']]} and label(y) = {label[e['target']]} "
             f"and {e['type']}(x,y) = {e['value']})")
        assert holds(graph, f), f"rendered edge {e} does not hold when compiled"


def test_prompt_notes_match_compiler():
    root = os.path.join(os.path.dirname(__file__), "..")
    for ds in ("rival10", "cub200", "celeb-a", "coco"):
        text = open(os.path.join(root, ds, "config", "sampler", "llm.yaml")).read()
        notes = re.findall(r"'(rel_position|containment)\(x,y\) = \w+' indicates that (\w) ", text)
        assert notes, ds
        assert all(subj == "x" for _, subj in notes), (ds, notes)
