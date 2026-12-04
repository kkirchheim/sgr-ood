"""Generate every result table of the paper, and the numbers its prose quotes, from the result
files of the test runs (<dataset>/outputs/<run>/results.csv, mln-0.pt, test.log) and the CSVs in
paper-results/. The tables as submitted are in paper-results/reference/.

    python scripts/paper/make_paper_tables.py      # -> paper-results/generated/

The paper is the variant "textures-v1fix": the LLM and uniform KBs domingo-{llm,random}-it5-v1fix-seed1234
were searched on Textures with the fact-checked prompt (config/sampler/llm.yaml), tested under the
v1fix-full-* run names; the RIVAL-10 expert KB is expert-forall (synthall-full-expert-forall). The
other variant names below (synthonly, synthnoadd) are earlier drafts whose KBs are not part of this
release.

Writes paper-results/generated/:
    tab-results-joint.tex       Table 1 (tab:results-joint)
    tab-components.tex          component ablation (tab:component-ablation-nex2)
    tab-rotation.tex            rotated Celeb-A, expert KB (tab:ablation_celeba)
    tab-breakdown-<ds>.tex      per-OOD breakdowns (tab:breakdown-<ds>)
    tab-domain-size.tex         raw vs normalized counts (tab:domain-size-mln)
    tab-fusion-rules.tex        fusion rules (tab:fusion-ablation)
    tab-fusion-neural.tex       SGR + other neural detectors (tab:fusion-generalization-neural)
    tab-backbones.tex           classifier backbones (tab:backbone-comparison)
    tab-coco.tex                COCO (tab:coco-results)
    kb-<ds>-<llm|random>.tex    selected knowledge bases (fig:kb-<ds>)
    values.tex                  \\pval{<key>} for numbers quoted in the prose
    provenance.md               which run produced which table

Convention (as the paper): seed 0, metrics per OOD test set, then the mean over the five OOD
test sets (Textures is validation only). Best / second best are marked on the printed
(rounded) values, so ties get the same mark.
"""
from __future__ import annotations

import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
VARIANT = os.environ.get("PAPER_VARIANT", "textures-v1fix")
assert VARIANT in ("", "synthonly", "synthnoadd", "synthnoadd-v1fix", "textures-v1fix"), VARIANT
# *-v1fix: every synthnoadd rule (expert-forall, hidden rows, re-mined Logic-OOD, O_max 5), v1fix KBs below
BASE = "synthnoadd" if VARIANT.endswith("-v1fix") else VARIANT
OUT = REPO / "paper-results" / ("generated" + (f"-{VARIANT}" if VARIANT != "textures-v1fix" else ""))
sys.path.insert(0, str(REPO))
import compiler as kbc  # noqa: E402  (parser only; needs lark, not torch)

DS = ["rival10", "cub200", "celeb-a"]  # Table 1 column order
OODS = ["Places365", "iNaturalist", "ImageNetO", "FoolingImages", "NINCO"]
KB = {  # role -> KB name per dataset
    "llm": dict.fromkeys(DS, "domingo-llm-it5-seed1234"),
    "random": dict.fromkeys(DS, "domingo-random-it5-seed1234"),
    "expert": {"rival10": "expert-conj", "cub200": "expert-conj", "celeb-a": "expert-conj-rot"},
}
if BASE == "synthonly":
    KB["llm"] = dict.fromkeys(DS, "synthonly-seed1234")
    KB["random"] = dict.fromkeys(DS, "synthonly-random-seed1234")
elif BASE == "synthnoadd":  # 2026-11-03: searched on SynthNoAddMix (Textures + 5640 distorted ID graphs)
    KB["llm"] = dict.fromkeys(DS, "synthnoadd-mix-seed1234")
    KB["random"] = dict.fromkeys(DS, "synthnoadd-random-seed1234")
    KB["expert"]["rival10"] = "expert-forall"  # every exists -> forall (user, 2026-11-03)
if VARIANT == "synthnoadd-v1fix":  # 2026-11-03 reruns with the v1fix prompt, v1fix-full-* tests
    KB["llm"] = dict.fromkeys(DS, "synthnoadd-mix-v1fix-seed1234")
    KB["random"] = dict.fromkeys(DS, "synthnoadd-random-v1fix-seed1234")
elif VARIANT == "textures-v1fix":  # the same reruns, searched on Textures (as the original paper)
    KB["llm"] = dict.fromkeys(DS, "domingo-llm-it5-v1fix-seed1234")
    KB["random"] = dict.fromkeys(DS, "domingo-random-it5-v1fix-seed1234")
W = "(weighted-interp)"
CITE = {"MSP": "hendrycks2016baseline", "EBO": "liu2020energy", "DICE": "sun2022dice", "NCI": "liu2025detecting",
        "Mahalanobis": "lee2018simple", "ViM": "wang2022vim", "SHE": "zhang2022out", "fDBD": "liu2023fast",
        "GEN": "liu2023gen", "CARef": "ling2025cadref", "CADRef": "ling2025cadref", "NECO": "ben2024neco",
        "MCM": "ming2022delving"}
# OOD validation data used (Table 1's "OOD Val." column), as printed in the paper
OOD_VAL = {"MSP": False, "EBO": False, "Mahalanobis": False, "SHE": False, "MCM": False}  # SHE: no tunable hyperparameter

PROV: list[str] = []
VALUES: dict[str, str] = {}


# ---------------------------------------------------------------- loading and formatting

def run_dir(ds: str, run: str) -> Path:
    return REPO / ds / "outputs" / run


ROTATIONS = [f"CelebA-rot{r}-split-0" for r in (90, 180, 270)]


def per_ood(ds: str, run: str, seed: int = 0, oods: list[str] = OODS) -> pd.DataFrame:
    p = run_dir(ds, run) / "results.csv"
    d = pd.read_csv(p, index_col=0)
    d = d[(d.Seed == seed) & d.Dataset.isin(oods)]
    if ds == "coco":  # this run predates the fused detectors' rename MLN+X -> SGR+X
        assert not d.Method.str.startswith("SGR+").any()
        d = d.assign(Method=d.Method.str.replace(r"^MLN\+", "SGR+", regex=True))
    n = d.groupby("Method").Dataset.nunique()
    assert len(n) and (n == len(oods)).all(), f"{p}: methods without all OOD sets: {list(n[n != len(oods)].index)}"
    return d


PENDING: list[str] = []  # variant only: runs that do not exist yet (their cells print --)


def mean_ood(ds: str, run: str, oods: list[str] = OODS) -> pd.DataFrame:
    """Method x {AUROC, FPR95}: mean over the OOD test sets."""
    if VARIANT and not (run_dir(ds, run) / "results.csv").is_file():
        PENDING.append(f"{ds}/{run}")
        return pd.DataFrame(columns=["AUROC", "FPR95"])
    g = per_ood(ds, run, oods=oods).groupby("Method")[["AUROC", "FPR95TPR"]].mean()
    return g.rename(columns={"FPR95TPR": "FPR95"})


def wfull(ds: str, role: str, backbone: str = "") -> str:
    prefix = "synthall-full" if VARIANT and (role != "expert" or KB[role][ds] == "expert-forall") else "domingo-wfull"
    if VARIANT.endswith("-v1fix") and role != "expert":
        prefix = "v1fix-full"
    if VARIANT == "textures-v1fix" and role == "expert" and KB[role][ds] != "expert-forall":
        prefix = "v1fix-full"  # 2026-11-04 reruns with the fixed PLL rule (domingo-wfull-* used pseudo-legacy)
    return f"{prefix}-{KB[role][ds]}{'-' + backbone if backbone else ''}"


def num(x: float, d: int = 2) -> str:
    """d decimals; a nonzero value that would print as 0.00 gets one more decimal (0.004)."""
    s = f"{x:.{d}f}"
    if x != 0 and float(s) == 0:
        s = f"{x:.{d + 1}f}"
    return s


@dataclass
class Cell:
    """One printed number; `higher` says which direction is better, None = never marked."""
    value: float | None
    higher: bool | None
    d: int = 2
    sign: bool = False

    @property
    def text(self) -> str:
        if self.value is None:
            return "--"
        s = num(self.value, self.d)
        return ("+" if self.sign and self.value >= 0 else "") + s


def mark(cols: list[list[Cell]], second: bool = True) -> list[list[str]]:
    """Bold the best, underline the second-best printed value of every column."""
    out = [[c.text for c in col] for col in cols]
    for j, col in enumerate(cols):
        vals = [float(c.text) for c in col if c.value is not None and c.higher is not None]
        if not vals:
            continue
        higher = next(c.higher for c in col if c.value is not None and c.higher is not None)
        ranked = sorted(set(vals), reverse=higher)
        for i, c in enumerate(col):
            if c.value is None or c.higher is None:
                continue
            if float(c.text) == ranked[0]:
                out[j][i] = f"\\textbf{{{c.text}}}"
            elif second and len(ranked) > 1 and float(c.text) == ranked[1]:
                out[j][i] = f"\\underline{{{c.text}}}"
    return out


def transpose(cols: list[list[str]]) -> list[list[str]]:
    return [list(r) for r in zip(*cols)]


def write(name: str, body: str, sources: list[str]) -> None:
    (OUT / name).write_text(f"% generated by scripts/paper/make_paper_tables.py -- do not edit\n"
                            f"% sources: {', '.join(sources)}\n{body}")
    PROV.append(f"| `{name}` | " + "<br>".join(f"`{s}`" for s in sources) + " |")


def val(key: str, x: float, d: int = 2) -> None:
    VALUES[key] = num(x, d)


def get(g: pd.DataFrame, m: str, metric: str) -> float | None:
    return float(g.loc[m, metric]) if m in g.index else None


# ---------------------------------------------------------------- tables

def table1() -> None:
    g = {(ds, r): mean_ood(ds, wfull(ds, r)) for ds in DS for r in KB}
    neural = ["MSP", "EBO", "DICE", "NCI", "Mahalanobis", "ViM", "SHE", "KNN", "fDBD", "GEN", "CARef", "CADRef",
              "NECO", "MCM"]
    knn_cite = "sun2022out"  # same key as the breakdowns (was bergman2020deep until 2026-11-05)
    rows: list[tuple[str, list[Cell]]] = []
    for m in neural:
        val_mark = "\\cmark" if OOD_VAL.get(m, True) else "\\xmark "
        label = f"{m}~\\cite{{{CITE.get(m, knn_cite)}}}\n    & {val_mark} & \\xmark"
        rows.append((label, [c for ds in DS for c in (Cell(get(g[ds, "llm"], m, "AUROC"), True),
                                                       Cell(get(g[ds, "llm"], m, "FPR95"), False))]))
    # Not rerun here: kirchheim2024out / kirchheim2025improving are other code bases. Values as
    # printed in the paper; None = "--" (omitted for CUB-200, zero rules for Logic-OOD on RIVAL10).
    # MLN-OOD rows (user, 2026-11-03): seed 0 of the thesis runs with the greedy KBs mined with base
    # detector ViM (paper-results/greedy-kb-seed0.csv); the thesis seed-0 baselines equal this draft's.
    gk = pd.read_csv(REPO / "paper-results" / "greedy-kb-seed0.csv", comment="#").set_index(["dataset", "method"])
    def greedy(m: str) -> list:
        return [None if (ds, m) not in gk.index else gk.loc[(ds, m), k] for ds in DS for k in ("AUROC", "FPR95")]
    # synthnoadd: Logic-OOD re-mined greedily with ViM as confidence detector accepts no constraint on
    # Celeb-A or RIVAL-10 (<ds>/outputs/logic-ood-mining-multiseed10-vim-*), so it reduces to ViM: "--"
    logic = [None] * 6 if BASE == "synthnoadd" else [None, None, None, None, 50.0, 100.0]
    static = [("Logic-OOD~\\cite{kirchheim2024out}", logic, 1),
              ("MLN-OOD~\\cite{kirchheim2025improving}", greedy("MLN(kirchheim)"), 2),
              ("MLN-OOD+ViM~\\cite{kirchheim2025improving}", greedy("MLN(kirchheim)+ViM"), 2)]
    for label, vs, d in static:
        rows.append((f"{label}\n    & \\cmark & Greedy~\\cite{{kirchheim2025improving}}",
                     [Cell(v, i % 2 == 0, d) for i, v in enumerate(vs)]))
    n_baseline = len(rows)
    sgr = [("SGR (ours)", "\\cmark & Evolution+LLM", "llm", "SGR"),
           ("SGR+ViM, multiplicative (ours)", "\\cmark & Evolution+LLM", "llm", "SGR+ViM (multiplicative)"),
           ("SGR+ViM, additive (ours)", "\\cmark & Evolution+LLM", "llm", "SGR+ViM (additive)"),
           ("SGR+ViM (ours)", "\\cmark & Evolution+LLM", "llm", f"SGR+ViM {W}"),
           None,
           ("SGR (ours)", "\\xmark  & Expert", "expert", "SGR"),
           ("SGR+ViM, multiplicative (ours)", "\\xmark  & Expert", "expert", "SGR+ViM (multiplicative)"),
           ("SGR (ours)", "\\cmark & Evolution+Uniform", "random", "SGR"),
           ("SGR+ViM, multiplicative (ours)", "\\cmark & Evolution+Uniform", "random", "SGR+ViM (multiplicative)")]
    if VARIANT:  # additive and weighted fusion for the expert and uniform KBs too (user, 2026-11-03)
        for role, cols in (("random", "\\cmark & Evolution+Uniform"), ("expert", "\\xmark  & Expert")):
            i = sgr.index(("SGR+ViM, multiplicative (ours)", cols, role, "SGR+ViM (multiplicative)")) + 1
            sgr[i:i] = [("SGR+ViM, additive (ours)", cols, role, "SGR+ViM (additive)"),
                        ("SGR+ViM (ours)", cols.replace("\\xmark ", "\\cmark"), role, f"SGR+ViM {W}")]
    if BASE == "synthonly":  # searched against synthetic distortions of ID data: no OOD data, except the
        # weighted fusion rule, whose weight is still tuned against Textures
        sgr = [s if s is None or s[3] == f"SGR+ViM {W}" else (s[0], s[1].replace("\\cmark", "\\xmark "), *s[2:])
               for s in sgr]
    breaks = []
    for s in sgr:
        if s is None:
            breaks.append(len(rows))
            continue
        name, cols, role, m = s
        rows.append((f"\\rowcolor{{gray!5}} {name}\n    & {cols}",
                     [c for ds in DS for c in (Cell(get(g[ds, role], m, "AUROC"), True),
                                                Cell(get(g[ds, role], m, "FPR95"), False))]))
    # synthnoadd (user, 2026-11-03): multiplicative and additive rows commented out of the table;
    # they take no part in the best/second-best marks, and their values are still written
    hidden = {i for i, (label, _) in enumerate(rows)
              if BASE == "synthnoadd" and re.search(r"SGR\+ViM, (multiplicative|additive)", label)}
    shown = [i for i in range(len(rows)) if i not in hidden]
    marked = dict(zip(shown, transpose(mark(transpose([rows[i][1] for i in shown])))))
    cells = [marked[i] if i in marked else [c.text for c in rows[i][1]] for i in range(len(rows))]
    L = ["\\begin{tabular}{lcc cccccc}", "\\hline",
         "\\multirow{2}{*}{\\textbf{Method}} &", "\\multirow{2}{*}{\\textbf{OOD Val.}} &",
         "\\multirow{2}{*}{\\textbf{KB}} &", "\\multicolumn{2}{c}{\\textbf{RIVAL10}} &",
         "\\multicolumn{2}{c}{\\textbf{CUB-200}} &", "\\multicolumn{2}{c}{\\textbf{Celeb-A}} \\\\",
         "\\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}", "& & &",
         "AUROC $\\uparrow$ & FPR95 $\\downarrow$ &", "AUROC $\\uparrow$ & FPR95 $\\downarrow$ &",
         "AUROC $\\uparrow$ & FPR95 $\\downarrow$ \\\\", "\\hline"]
    for i, ((label, _), c) in enumerate(zip(rows, cells)):
        if i == n_baseline or i in breaks:
            L.append("\\hline")
        line = f"{label} & " + " & ".join(c) + " \\\\"
        L.append("\n".join("% " + x for x in line.split("\n")) if i in hidden else line)
    L += ["\\hline", "\\end{tabular}", ""]
    write("tab-results-joint.tex", "\n".join(L), [wfull(ds, r) + f" ({ds})" for r in KB for ds in DS]
          + ["Logic-OOD row: " + ("re-mined with ViM, 0 rules (logic-ood-mining-multiseed10-vim-*)" if BASE == "synthnoadd" else "values printed in the original paper (not rerun)"), "MLN-OOD rows: paper-results/greedy-kb-seed0.csv (thesis, seed 0)"])
    for ds in DS:
        for r in KB:
            for m, key in [("SGR", "sgr"), ("SGR+ViM (multiplicative)", "sgr+vim"),
                           ("SGR+ViM (additive)", "sgr+vim-add"), (f"SGR+ViM {W}", "sgr+vim-w")]:
                if m not in g[ds, r].index:
                    continue
                val(f"{ds}/{r}/{key}/auroc", g[ds, r].AUROC[m])
                val(f"{ds}/{r}/{key}/fpr95", g[ds, r].FPR95[m])
        for m in neural:
            val(f"{ds}/{m.lower()}/auroc", g[ds, "llm"].AUROC[m])
            val(f"{ds}/{m.lower()}/fpr95", g[ds, "llm"].FPR95[m])


COMPONENTS = [("Full SGR", "SGR"), ("Unary only", "MLN (unary-only)"), ("Relational only", "MLN (relations-only)"),
              None, ("Object count", "ObjectCount"), ("Object freq.", "ObjectFreq"),
              ("Relation freq.", "RelationFreq")]


def has_relational(ds: str, kb: str, unary: bool = False) -> bool:
    """Whether the KB has a constraint with (unary=True: without) a binary predicate."""
    import yaml
    cs = yaml.safe_load((REPO / ds / "config" / "constraints" / f"{kb}.yaml").read_text())
    return any(bool(re.search(r"rel_position|containment", c)) != unary for c in cs)


def components() -> None:
    order = ["celeb-a", "cub200", "rival10"]
    g = {ds: mean_ood(ds, wfull(ds, "llm")) for ds in order}
    rows = [r for r in COMPONENTS if r]
    cols = []
    for ds in order:
        rel = has_relational(ds, KB["llm"][ds])
        una = has_relational(ds, KB["llm"][ds], unary=True)
        for metric, higher in [("AUROC", True), ("FPR95", False)]:
            col = []
            for _, m in rows:
                # without relational (unary) constraints the relational-only (unary-only) variant is undefined
                v = None if ((m == "MLN (relations-only)" and not rel) or (m == "MLN (unary-only)" and not una)) \
                    else get(g[ds], m, metric)
                col.append(Cell(v, higher))
            cols.append(col)
    # 2026-11-04: one "AUROC / FPR95" column per dataset (was two columns each) so the table needs
    # less width and is shrunk less by \resizebox; marking is still per metric
    marked = mark(cols)
    cells = transpose([[f"{a}\\,/\\,{f}" for a, f in zip(marked[k], marked[k + 1])]
                       for k in range(0, len(marked), 2)])
    L = ["\\begin{tabular}{l ccc}", "  \\toprule",
         "  & \\multicolumn{3}{c}{AUROC$\\uparrow$\\,/\\,FPR95$\\downarrow$} \\\\",
         "  \\cmidrule(lr){2-4}",
         "  Component & \\textbf{Celeb-A} & \\textbf{CUB-200} & \\textbf{RIVAL10} \\\\", "  \\midrule"]
    i = 0
    for r in COMPONENTS:
        if r is None:
            L.append("  \\midrule")
            continue
        L.append(f"  {r[0]} & " + " & ".join(cells[i]) + " \\\\")
        i += 1
    L += ["  \\bottomrule", "\\end{tabular}", ""]
    write("tab-components.tex", "\n".join(L), [wfull(ds, "llm") + f" ({ds})" for ds in order])
    for ds in order:
        for _, m in rows:
            if m in g[ds].index:
                k = m.lower().replace("mln (", "").replace(")", "")
                val(f"{ds}/llm/{k}/auroc", g[ds].AUROC[m])
                val(f"{ds}/llm/{k}/fpr95", g[ds].FPR95[m])


def rotation() -> None:
    o = 5 if BASE == "synthnoadd" else 10  # synthnoadd: O_max=5, the cap of the search (user, 2026-11-03)
    runs = {k: f"domingo-rot-expert-conj-rot-o10-{k}" if o == 10 else f"synthall-rot-expert-conj-rot-o{o}-{k}"
            for k in ("std", "rot")}
    g = {k: mean_ood("celeb-a", r, OODS if k == "std" else ROTATIONS) for k, r in runs.items()}
    comp = [("Full", "SGR"), ("Unary only", "MLN (unary-only)"), ("Relational only", "MLN (relations-only)")]
    blocks = [("expert", comp)]
    if VARIANT:  # second block: the learned KB at the same O_max
        lruns = {k: f"synthall-rot-{KB['llm']['celeb-a']}-o{o}-{k}" for k in ("std", "rot")}
        lg = {k: mean_ood("celeb-a", r, OODS if k == "std" else ROTATIONS) for k, r in lruns.items()}
        blocks = [("expert", comp), ("llm", comp)]
        runs.update({f"llm-{k}": r for k, r in lruns.items()})
    rows = []  # (label, role, method) or None for a rule, or a str for a block header
    for role, rs in blocks:
        if VARIANT:
            rows.append("Expert KB" if role == "expert" else "Learned KB")
        rows += [(n, role, m) for n, m in rs]
    rows += [None, ("Object count", "expert", "ObjectCount")]
    ms = [r for r in rows if isinstance(r, tuple)]
    src = {"expert": g, "llm": lg if VARIANT else g}
    def defined(role: str, m: str) -> bool:
        kb = KB[role]["celeb-a"]
        return not ((m == "MLN (relations-only)" and not has_relational("celeb-a", kb))
                    or (m == "MLN (unary-only)" and not has_relational("celeb-a", kb, unary=True)))
    cols = [[Cell(get(src[role][k], m, metric) if defined(role, m) else None, higher, 2) for _, role, m in ms]
            for k in ("std", "rot") for metric, higher in [("AUROC", True), ("FPR95", False)]]
    cells = transpose(mark(cols, second=False))
    L = ["\\begin{tabular}{l cc cc}", "    \\toprule",
         "    & \\multicolumn{2}{c}{Standard OOD} & \\multicolumn{2}{c}{Rotation} \\\\",
         "    \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
         "    Component & AUROC\\,$\\uparrow$ & FPR95\\,$\\downarrow$", "              & AUROC\\,$\\uparrow$ & "
         "FPR95\\,$\\downarrow$ \\\\", "    \\midrule"]
    i = 0
    for r in rows:
        if r is None:
            L.append("    \\midrule")
            continue
        if isinstance(r, str):
            L.append(f"    \\multicolumn{{5}}{{l}}{{\\emph{{{r}}}}} \\\\")
            continue
        L.append(f"    {r[0]} & " + " & ".join(cells[i]) + " \\\\")
        i += 1
    L += ["    \\bottomrule", "  \\end{tabular}", ""]
    write("tab-rotation.tex", "\n".join(L), [f"celeb-a/{r}" for r in runs.values()])
    for role in dict(blocks):
        for k in ("std", "rot"):
            for m in ["SGR", "MLN (unary-only)", "MLN (relations-only)", "ObjectCount"]:
                key = m.lower().replace("mln (", "").replace(")", "")
                pre = "" if role == "expert" else "llm-"
                val(f"celeb-a/{pre}rot-{k}/{key}/auroc", src[role][k].AUROC[m])
                val(f"celeb-a/{pre}rot-{k}/{key}/fpr95", src[role][k].FPR95[m])


BREAKDOWN = ["MSP", "EBO", "DICE", "NCI", "Mahalanobis", "ViM", "SHE", "KNN", "fDBD", "GEN", "NECO", "MCM",
             "SGR", "SGR+ViM (multiplicative)"]


def breakdowns() -> None:
    # textures-v1fix: weighted fusion is the fusion rule (user, 2026-11-04)
    fused = f"SGR+ViM {W}" if VARIANT == "textures-v1fix" else "SGR+ViM (multiplicative)"
    rows = [fused if m == "SGR+ViM (multiplicative)" else m for m in BREAKDOWN]
    fused_label = "SGR+ViM (ours)" if VARIANT == "textures-v1fix" else "SGR+ViM, mult. (ours)"
    for ds in DS:
        run = wfull(ds, "llm")
        d = per_ood(ds, run)
        cols: list[list[Cell]] = []
        for o in OODS + ["mean"]:
            for metric, higher in [("AUROC", True), ("FPR95TPR", False)]:
                col = []
                for m in rows:
                    r = d[d.Method == m].set_index("Dataset")[metric]
                    col.append(Cell(float(r.mean() if o == "mean" else r[o]), higher, 1))
                cols.append(col)
        # one decimal, best only, no 0.004-style extra digit (as the paper's breakdowns)
        for col in cols:
            for c in col:
                c.value = round(c.value, 1) + 0.0
        cells = transpose(mark(cols, second=False))
        L = ["\\begin{tabular}{lccccc|c}", "\\hline",
             "Method & Places365 & iNaturalist & ImageNet-O & FoolingImages & NINCO & \\textbf{Mean} \\\\", "\\hline"]
        for m, c in zip(rows, cells):
            if m.startswith("SGR"):
                label = "\\rowcolor{gray!5} " + ("SGR (ours)" if m == "SGR" else fused_label)
            else:
                label = f"{m}~\\cite{{{CITE.get(m, 'sun2022out')}}}"
            L.append(f"{label} & " + " & ".join(f"{c[2 * j]}/{c[2 * j + 1]}" for j in range(len(OODS) + 1)) + " \\\\")
        L += ["\\hline", "\\end{tabular}", ""]
        write(f"tab-breakdown-{ds}.tex", "\n".join(L), [f"{ds}/{run}"])


def domain_size() -> None:
    order = ["celeb-a", "cub200", "rival10"]
    runs = {ds: f"{'synthall' if VARIANT else 'domingo'}-normmln-{KB['llm'][ds]}" for ds in order}
    g = {ds: mean_ood(ds, r) for ds, r in runs.items()}
    ms = [("SGR (counts)", "SGR"), ("SGR (normalized)", "MLN (normalized)")]  # DA-MLN dropped 2026-11-05: identity for these KBs
    cols = [[Cell(get(g[ds], m, metric), higher) for _, m in ms]
            for ds in order for metric, higher in [("AUROC", True), ("FPR95", False)]]
    cells = transpose(mark(cols, second=False))
    L = ["\\begin{tabular}{lccc}", "\\toprule",
         "\\textbf{Method} & \\textbf{Celeb-A} & \\textbf{CUB-200} & \\textbf{RIVAL10} \\\\", "\\midrule"]
    for (name, _), c in zip(ms, cells):
        L.append(f"{name} & " + " & ".join(f"{c[2 * j]}/{c[2 * j + 1]}" for j in range(len(order))) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", ""]
    write("tab-domain-size.tex", "\n".join(L), [f"{ds}/{r}" for ds, r in runs.items()])


def selected_weights(ds: str, run: str) -> dict[str, float]:
    log = (run_dir(ds, run) / "test.log").read_text()
    pat = re.compile(r"\] - (.+ \(weighted-interp\)): weights \(sgr, vim\) = \(([0-9.]+), ")
    return {m[1]: float(m[2]) for m in pat.finditer(re.sub(r"\x1b\[[0-9;]*m", "", log))}


def fusion_rules() -> None:
    g = {ds: mean_ood(ds, wfull(ds, "llm")) for ds in DS}
    ms = [("Multiplicative", "SGR+ViM (multiplicative)"), ("Additive", "SGR+ViM (additive)"),
          ("Minimum", "SGR+ViM (min)"), ("Maximum", "SGR+ViM (max)"),
          ("Weighted (interp.)", f"SGR+ViM {W}"), ("Weighted (free)", "SGR+ViM (weighted-free)")]
    cols = [[Cell(get(g[ds], m, metric), higher) for _, m in ms]
            for ds in DS for metric, higher in [("AUROC", True), ("FPR95", False)]]
    cells = transpose(mark(cols, second=False))
    L = ["\\begin{tabular}{lccc}", "\\toprule",
         "\\textbf{Fusion} & \\textbf{RIVAL10} & \\textbf{CUB-200} & \\textbf{Celeb-A} \\\\", "\\midrule"]
    for (name, _), c in zip(ms, cells):
        L.append(f"{name} & " + " & ".join(f"{c[2 * j]}/{c[2 * j + 1]}" for j in range(len(DS))) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", ""]
    write("tab-fusion-rules.tex", "\n".join(L), [wfull(ds, "llm") + f" ({ds})" for ds in DS])
    for ds in DS:
        for _, m in ms:
            k = m.removeprefix("SGR+ViM (").removesuffix(")")
            val(f"{ds}/llm/fusion-{k}/auroc", g[ds].AUROC[m])
            val(f"{ds}/llm/fusion-{k}/fpr95", g[ds].FPR95[m])
        val(f"{ds}/llm/sgr+vim-w/alpha", selected_weights(ds, wfull(ds, "llm"))[f"SGR+ViM {W}"])


def fusion_neural() -> None:
    g = {ds: mean_ood(ds, wfull(ds, "llm")) for ds in DS}
    xs = ["MCM", "NCI", "EBO", "DICE", "ViM"]
    fused = {x: f"SGR+{x} (multiplicative)" if x in ("ViM", "Mahalanobis") else f"SGR+{x}" for x in xs}
    if VARIANT == "textures-v1fix":  # weighted fusion, alpha tuned per detector (user, 2026-11-04)
        fused = {x: f"SGR+{x} {W}" for x in xs}
    rows = []
    for x in xs:
        cells = []
        for ds in DS:
            a, f = g[ds].AUROC[fused[x]], g[ds].FPR95[fused[x]]
            cells += [num(a), num(f), Cell(a - g[ds].AUROC[x], True, sign=True)]
        rows.append(cells)
    # no bold: a single bold gain read as a highlighted result (user, 2026-11-05)
    L = ["\\begin{tabular}{l ccc ccc ccc}", "\\toprule",
         "& \\multicolumn{3}{c}{\\textbf{RIVAL10}} & \\multicolumn{3}{c}{\\textbf{CUB-200}} & "
         "\\multicolumn{3}{c}{\\textbf{Celeb-A}} \\\\",
         "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}",
         "Detector & AUROC & FPR95 & $\\Delta$AUROC & AUROC & FPR95 & $\\Delta$AUROC & AUROC & FPR95 & "
         "$\\Delta$AUROC \\\\", "\\midrule"]
    for x, r in zip(xs, rows):
        txt = [c.text if isinstance(c, Cell) else c for c in r]
        L.append(f"SGR+{x}~\\cite{{{CITE[x]}}} & " + " & ".join(txt) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", ""]
    write("tab-fusion-neural.tex", "\n".join(L), [wfull(ds, "llm") + f" ({ds})" for ds in DS])
    for ds in DS:
        for x in xs:
            val(f"{ds}/llm/sgr+{x.lower()}/gain", g[ds].AUROC[fused[x]] - g[ds].AUROC[x])


def backbones() -> None:
    bbs = [("ResNet-18", "resnet18"), ("ResNet-50", ""), ("ViT", "vit")]
    L = ["\\begin{tabular}{lccc}", "\\toprule",
         " \\textbf{Detector} & \\textbf{ResNet-18} & \\textbf{ResNet-50} & \\textbf{ViT} \\\\"]
    src = []
    spread: dict[str, dict[str, float]] = {"ViM": {}, "SGR": {}, "SGR+ViM": {}}
    for ds, title in [("rival10", "RIVAL10"), ("cub200", "CUB-200"), ("celeb-a", "Celeb-A")]:
        g = {b: mean_ood(ds, wfull(ds, "llm", b)) for _, b in bbs}
        src += [wfull(ds, "llm", b) + f" ({ds})" for _, b in bbs]
        ms = [("ViM", "ViM"), ("SGR", "SGR"), ("SGR+ViM", "SGR+ViM (multiplicative)")]
        if VARIANT == "textures-v1fix":  # weighted fusion is the fusion rule (user, 2026-11-04)
            ms[2] = ("SGR+ViM", f"SGR+ViM {W}")
        # best per dataset block, AUROC and FPR95 separately: mark on one flattened column each
        flat = {metric: [Cell(get(g[b], m, metric), higher) for _, m in ms for _, b in bbs]
                for metric, higher in [("AUROC", True), ("FPR95", False)]}
        mk = {k: mark([v], second=False)[0] for k, v in flat.items()}
        L += ["\\midrule", f"\\multicolumn{{4}}{{c}}{{\\textbf{{{title}}}}} \\\\", "\\midrule"]
        for i, (name, _) in enumerate(ms):
            cells = [f"{mk['AUROC'][i * 3 + j]} / {mk['FPR95'][i * 3 + j]}" for j in range(3)]
            L.append(f"  {name} & " + " & ".join(cells) + " \\\\")
        # prose: AUROC range over the three backbones, per detector
        for name, m in ms:
            a = [get(g[b], m, "AUROC") for _, b in bbs]
            spread[name][ds] = max(a) - min(a)
            val(f"{ds}/backbones/{name.lower()}/auroc-spread", spread[name][ds], 1)
    for name in spread:
        val(f"backbones/{name.lower()}/auroc-spread-max", max(spread[name].values()), 1)
    L += ["\\bottomrule", "\\end{tabular}", ""]
    write("tab-backbones.tex", "\n".join(L), src)


def coco() -> None:
    # textures-v1fix: COCO searched with the v1fix prompt (2026-11-04), tested with the old COCO overrides
    run = ("domingo-test-domingo-llm-it5-v1fix-seed1234" if VARIANT == "textures-v1fix"
           else "domingo-test-domingo-llm-it5-seed1234")
    g = mean_ood("coco", run)
    # prose: size of the COCO KB and how many of its constraints use a binary (relation) predicate
    import yaml
    kb_path = REPO / "coco" / "config" / "constraints" / f"{run.removeprefix('domingo-test-')}.yaml"
    if kb_path.is_file():
        cs = yaml.safe_load(kb_path.read_text())
        val("coco/kb-llm/n-constraints", len(cs), 0)
        val("coco/kb-llm/n-relational", sum(bool(re.search(r"\w\(\s*\w+\s*,\s*\w+\s*\)", c)) for c in cs), 0)
    else:
        PENDING.append(str(kb_path.relative_to(REPO)))
    ms = {"NECO": "NECO", "KNN": "KNN", "ViM": "ViM", "SGR+ViM (additive)": "SGR+ViM (additive)",
          "SGR+ViM": "SGR+ViM (multiplicative)", "SGR": "SGR", "MSP": "MSP", "NCI": "NCI"}
    shown = list(ms)
    if VARIANT == "textures-v1fix":  # weighted fusion only, as in Table 1 (user, 2026-11-04)
        ms["SGR+ViM (weighted)"] = f"SGR+ViM {W}"
        shown = [k for k in ms if k not in ("SGR+ViM (additive)", "SGR+ViM")]
    order = sorted(shown, key=lambda k: -g.AUROC[ms[k]])
    cols = [[Cell(g.loc[ms[k], metric], higher) for k in order] for metric, higher in [("AUROC", True),
                                                                                        ("FPR95", False)]]
    cells = transpose(mark(cols))
    L = ["\\begin{tabular}{lcc}", "    \\toprule",
         "    \\textbf{Method} & \\textbf{AUROC $\\uparrow$} & \\textbf{FPR95 $\\downarrow$} \\\\", "    \\midrule"]
    # weighted fusion is the default rule, so its row is plain "SGR+ViM" (user, 2026-11-04); the ms keys
    # stay distinct because they also name the \pval keys below
    shown_name = {"SGR+ViM (weighted)": "SGR+ViM"} if VARIANT == "textures-v1fix" else {}
    for k, c in zip(order, cells):
        L.append(f"    {shown_name.get(k, k):<24} & " + " & ".join(c) + " \\\\")
    L += ["    \\bottomrule", "\\end{tabular}", ""]
    write("tab-coco.tex", "\n".join(L), [f"coco/{run}"])
    for k, m in ms.items():
        key = k.lower().replace(" (additive)", "-add").replace(" (weighted)", "-w")
        val(f"coco/{key}/auroc", g.AUROC[m])
        val(f"coco/{key}/fpr95", g.FPR95[m])


# --- KB listings in the main text's notation (user, 2026-11-05): an atom attr(x) = v is the predicate
# V(x) in small caps, attr(x) != v is \lnot V(x), a relation rel(x,y) = v is V(x,y) (Fig. 4: ABOVE(x, y));
# multi-word values in camel case like \textsc{sitsOn} (an underscore vanishes in small caps), the
# article of "a_face" / "an_eye" dropped. Quantifiers "\forall x.\," with scope to the end of the formula
# (Fig. 4: "\exists x\, \exists y.\,"). Formulas are parsed with compiler.py's grammar and printed back
# with the fewest parentheses, plus explicit ones for an \land inside an \lor; every formula is re-parsed
# from a plain-text rendering of the same tree to check that the notation changes nothing.
_KB_PARSER = None
_PREC = {"->": 1, "or": 2, "and": 3}  # compiler grammar: -> (right-assoc) < or < and


def kb_pred_name(value: str) -> str:
    w = re.sub(r"^an?_", "", value).split("_")
    return w[0] + "".join(t[:1].upper() + t[1:] for t in w[1:])


def _kb_render(node, latex: bool, names: dict | None, last: bool = True) -> str:
    """`last`: nothing follows this node in its context, so a quantifier needs no parentheses."""
    if isinstance(node, kbc.Tree):
        return _kb_render(node.children[0], latex, names, last)
    if isinstance(node, kbc.Pred):
        args = ",".join(node.vars)
        if not latex:
            return f"{node.name}({args})" + ("" if node.const is None else f" {'!=' if node.op == '!=' else '='} {node.const}")
        name = node.name if node.const is None else kb_pred_name(node.const)
        if names is not None:
            names.setdefault(name, set()).add((node.name, node.const, len(node.vars)))
        neg = "\\lnot " if node.op == "!=" else ""
        return f"{neg}\\textsc{{{name}}}({args})"
    if isinstance(node, kbc.QNode):
        qs, body = [], node
        while isinstance(body, kbc.QNode):
            qs.append((body.qtype, body.var))
            body = body.body
        if latex:
            pre = "\\, ".join(("\\forall " if q == "forall" else "\\exists ") + v for q, v in qs) + ".\\, "
        else:
            pre = " ".join(f"{q} {v}" for q, v in qs) + " "
        out = pre + _kb_render(body, latex, names, True)
        return out if last else f"({out})"
    assert isinstance(node, kbc.BinOp), node
    p = _PREC[node.op]

    def side(child, right: bool) -> str:
        cp = _PREC.get(getattr(child, "op", None), 9) if isinstance(child, kbc.BinOp) else 9
        paren = cp < p or (node.op == "->" and cp == p and not right) or (node.op == "or" and cp == 3 and latex)
        r = _kb_render(child, latex, names, last=(last and right) or paren)
        return f"({r})" if paren else r
    op = {"->": "\\rightarrow", "and": "\\land", "or": "\\lor"}[node.op] if latex else node.op
    return f"{side(node.left, False)} {op} {side(node.right, True)}"


def _kb_same(a, b) -> bool:
    if isinstance(a, kbc.Tree):
        return _kb_same(a.children[0], b)
    if isinstance(b, kbc.Tree):
        return _kb_same(a, b.children[0])
    if type(a) is not type(b):
        return False
    if isinstance(a, kbc.Pred):
        return (a.name, a.vars, a.const, a.op) == (b.name, b.vars, b.const, b.op)
    if isinstance(a, kbc.QNode):
        return (a.qtype, a.var) == (b.qtype, b.var) and _kb_same(a.body, b.body)
    return a.op == b.op and _kb_same(a.left, b.left) and _kb_same(a.right, b.right)


def kb_formula(c: str, names: dict) -> str:
    """One KB formula in the paper's notation; `names` collects predicate name -> source atoms."""
    global _KB_PARSER
    if _KB_PARSER is None:
        _KB_PARSER = kbc.Lark(kbc.grammar, parser="lalr", transformer=kbc.ASTMaker())
    tree = _KB_PARSER.parse(c)
    plain = _kb_render(tree, False, None)
    assert _kb_same(tree, _KB_PARSER.parse(plain)), (c, plain)  # parenthesisation keeps the tree
    return _kb_render(tree, True, names)


KB_WRAP = 60  # visible characters that fit one line of the one-column KB box (\small)


def kb_wrap(f: str) -> str:
    """Break an overlong formula at the conjunction nearest its middle (continuation indented)."""
    import re
    vis = lambda t: len(re.sub(r"\\(textsc|,)|[{}]|\\(land|lor|lnot|rightarrow|forall|exists) ?", "x", t))
    if vis(f) <= KB_WRAP:
        return f
    parts = f.split(" \\land ")
    if len(parts) < 2:
        return f
    cut = min(range(1, len(parts)), key=lambda i: abs(vis(" \\land ".join(parts[:i])) - vis(f) / 2))
    return " \\land ".join(parts[:cut]) + " \\land \\\\\n&\\quad\\qquad " + " \\land ".join(parts[cut:])


def knowledge_bases() -> None:
    import yaml
    for ds in DS:
        names: dict[str, set] = {}  # one namespace per dataset (both listings of it)
        for role in ("llm", "random"):
            p = REPO / ds / "config" / "constraints" / f"{KB[role][ds]}.yaml"
            if VARIANT and not p.is_file():
                PENDING.append(str(p.relative_to(REPO)))
                continue
            cs = yaml.safe_load(p.read_text())
            val(f"{ds}/kb-{role}/n-constraints", len(cs), 0)
            # learned weight w_i of each formula, from the main-results run's MLN (same order as the yaml)
            import torch
            mp = REPO / ds / "outputs" / wfull(ds, role) / "mln-0.pt"
            ws = torch.load(mp, weights_only=False, map_location="cpu").flatten().tolist()  # mln-0.pt holds the weight tensor
            assert len(ws) == len(cs), f"{mp}: {len(ws)} weights for {len(cs)} formulas"
            body = " \\\\\n".join(f"{w:.2f} &\\quad " + kb_wrap(kb_formula(c, names)) for c, w in zip(cs, ws))
            # inline (not \[...\]) so the listing is left-aligned in its box (one-column figure)
            write(f"kb-{ds}-{role}.tex", f"\\noindent$\\displaystyle\\begin{{aligned}}\n{body}\n\\end{{aligned}}$\n",
                  [str(p.relative_to(REPO)), str(mp.relative_to(REPO))])
        clash = {n: sorted(map(str, a)) for n, a in names.items() if len(a) > 1}
        assert not clash, f"{ds}: distinct atoms share a predicate name: {clash}"


def prose_values() -> None:
    """Numbers the prose quotes that no table prints."""
    for ds in DS:
        for role in ("llm", "expert"):
            for n in (1, 3, 5, 7, 10, 20):
                pre = "synthall-omax" if VARIANT and role == "llm" else "domingo-omax"
                if VARIANT == "textures-v1fix" and role == "expert" and KB[role][ds] != "expert-forall":
                    pre = "v1fix-omax"  # 2026-11-04 fixed-PLL reruns (domingo-omax-* used pseudo-legacy)
                run =f"{pre}-{KB[role][ds]}-o{n}"
                if (run_dir(ds, run) / "results.csv").is_file():
                    val(f"{ds}/{role}/omax-{n}/sgr/auroc", mean_ood(ds, run).AUROC["SGR"], 1)
    sfx = f"_{VARIANT}" if VARIANT else ""
    c = pd.read_csv(REPO / "paper-results" / f"perception_corruption{sfx}.csv")
    ce = pd.read_csv(REPO / "paper-results" / "perception_corruption_expert.csv")
    for name, d in [("llm", c), ("expert", ce)]:
        for _, r in d.iterrows():
            comp = {"SGR": "full", "MLN (unary-only)": "unary-only", "MLN (relations-only)": "relations-only"}
            if r.component in comp:
                key = f"{r.dataset}/corrupt-{name}/{r['mode']}-{r.severity:g}/{comp[r.component]}"
                val(f"{key}/auroc", r.auroc_mean, 1)
                val(f"{key}/fpr95", r.fpr95_mean, 1)
        # largest AUROC loss of the full model under box jitter, over datasets and sigma
        full = d[d.component == "SGR"]
        clean = full[full.severity == 0].groupby("dataset").auroc_mean.first()
        jit = full[full["mode"] == "boxjitter"]
        val(f"corrupt-{name}/boxjitter/full/max-auroc-loss", float((clean[jit.dataset].values - jit.auroc_mean).max()), 1)
        for ds, r in d[(d.component == "MLN (relations-only)") & (d["mode"] == "boxjitter")].groupby("dataset"):
            val(f"{ds}/corrupt-{name}/boxjitter/relations-only/fpr95-min", r.fpr95_mean.min(), 1)
            val(f"{ds}/corrupt-{name}/boxjitter/relations-only/fpr95-max", r.fpr95_mean.max(), 1)
    # fig:fooling paragraph (motif rates among the ID faces, computed once for the paper)
    fc = REPO / "paper-results" / "fooling_claims.csv"
    if fc.is_file():
        f = pd.read_csv(fc).set_index("key").value
        # "present in more than X% of ID faces": the smaller of the two motif rates, rounded down
        val("celeb-a/fooling/motif-pct-floor", math.floor(f["motif-pct-min"]), 0)
    else:
        PENDING.append(str(fc.relative_to(REPO)))
    conv = pd.read_csv(REPO / "paper-results" / f"convergence{sfx}.csv")
    gaps = {}
    for ds, d in conv.groupby("dataset"):
        for _, r in d.iterrows():
            val(f"{ds}/convergence/gen{int(r.generation)}/test-auroc", r.test_auroc, 2)
            val(f"{ds}/convergence/gen{int(r.generation)}/test-auroc-1", r.test_auroc, 1)
        d = d.sort_values("generation")
        final, init = d.test_auroc.iloc[-1], d.test_auroc.iloc[0]
        val(f"{ds}/convergence/final/test-auroc", final)
        val(f"{ds}/convergence/final/test-auroc-1", final, 1)
        # first generation from which the selected KB's test AUROC stays at its final value
        changed = d.generation[d.test_auroc != final]
        settled = int(changed.max()) + 1 if len(changed) else int(d.generation.iloc[0])
        val(f"{ds}/convergence/settled-gen", settled, 0)
        gaps[ds] = abs(final - init)  # |final - generation 0|
        val(f"{ds}/convergence/init-gap", gaps[ds], 2)
        # relative reduction of the test error 100 - AUROC from generation 0 to the end, in percent
        val(f"{ds}/convergence/err-reduction-pct", 100 * ((100 - init) - (100 - final)) / (100 - init), 0)
    if {"cub200", "celeb-a"} <= gaps.keys():  # prose: "CUB-200 and Celeb-A are already within ..."
        val("convergence/init-gap-max/cub200-celeb-a", max(gaps["cub200"], gaps["celeb-a"]), 2)
    # final Pareto front of each search with the generation each KB first appeared
    # (scripts/paper/plot_convergence.py)
    pf = REPO / "paper-results" / f"convergence_pareto{sfx}.csv"
    if pf.is_file():
        par = pd.read_csv(pf)
        last = int(conv.generation.max())
        for ds, d in par.groupby("dataset"):
            sel = d[d.is_final_kb]
            if len(sel) == 1:
                val(f"{ds}/convergence/found-gen", int(sel.first_gen.iloc[0]), 0)
        val("convergence/pareto/n-total", len(par), 0)
        val("convergence/pareto/n-after-50", int((par.first_gen > 50).sum()), 0)
        val("convergence/pareto/n-last-gen", int((par.first_gen == last).sum()), 0)
    else:
        PENDING.append(str(pf.relative_to(REPO)))


def write_values() -> None:
    L = ["% generated by scripts/paper/make_paper_tables.py -- do not edit",
         "% \\pval{<key>}: a number quoted in the prose; an unknown key prints a bold ??",
         "\\providecommand{\\pval}[1]{\\ifcsname pval@#1\\endcsname\\csname pval@#1\\endcsname"
         "\\else\\textbf{??}\\fi}"]
    L += [f"\\expandafter\\def\\csname pval@{k}\\endcsname{{{v}}}" for k, v in sorted(VALUES.items())]
    (OUT / "values.tex").write_text("\n".join(L) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (table1, components, rotation, breakdowns, domain_size, fusion_rules, fusion_neural, backbones,
              coco, knowledge_bases, prose_values):
        try:
            f()
        except (FileNotFoundError, KeyError) as e:
            if not VARIANT:
                raise
            print(f"skipped {f.__name__} (inputs pending: {e})")
    if PENDING:
        print("pending runs:", *sorted(set(PENDING)), sep="\n  ")
    write_values()
    (OUT / "provenance.md").write_text(
        f"# Provenance of paper-results/{OUT.name}/\n\nGenerated by `scripts/paper/make_paper_tables.py` "
        "(seed 0, mean over the five OOD test sets).\n\n| file | source runs (`<dataset>/outputs/...`) |\n"
        "|---|---|\n" + "\n".join(PROV) + "\n")
    print(f"wrote {len(PROV)} files and {len(VALUES)} values to {OUT}")


if __name__ == "__main__":
    main()
