"""Appendix "Convergence and Overfitting" under Domingos semantics.

Per generation g: the individual with the highest validation AUROC in stats-<g>.csv (ties ->
fewer constraints, the KB-selection rule of extract-best-kb.py), and its held-out test AUROC
(mean over the five OOD test sets, ID = the ID test split) from population_eval.csv, which
scripts/popeval-sharded.sh writes. Dashed: running maximum of the test AUROC over the whole
population (an oracle; the published figure plotted this).

The y axis shows the test error 100 - AUROC on an inverted log scale, labelled in AUROC, so that
halving the error is the same distance at 90 and at 99.8 AUROC. Stars (on the curve): the generation
in which each knowledge base of the last generation's Pareto front (validation AUROC vs. number of
constraints) first appeared in the population; listed in paper-results/convergence_pareto<SFX>.csv.

Individuals are matched by position, not by signature: these searches predate the stale-signature
fix (docs/domingos-copy-notes.md), so stats-<g>.csv can name a constraint the individual no longer
had. stats-<g>.csv row i is individual i of the population of generation g, which is
state-<g-1>.pkl (state-initial-population.pkl, or stats-00000.csv's signatures, for g = 0; gen-0
signatures cannot be stale). The script asserts that the cached signatures line up.

Run after the population evaluations (scripts/paper/reproduce.sh):
    python scripts/paper/plot_convergence.py
"""
import os
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.ticker import FuncFormatter, LogLocator

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "paper-results"
# colours and markers as in plot_nsweep.py / plot_pareto_test.py
RUNS = [("Celeb-A", "celeb-a", "domingo-vllm-it5-seed1234", "#1f77b4", "o"),
        ("CUB-200", "cub200", "domingo-vllm-it5-seed1234", "#d62728", "s"),
        ("RIVAL10", "rival10", "domingo-vllm-pop1k-it5-seed1234", "#2ca02c", "^")]
VARIANT = os.environ.get("PAPER_VARIANT", "textures-v1fix")  # "synthonly": KBs searched on SynthOnlyDistorted
SFX = f"_{VARIANT}" if VARIANT else ""
KB_NAME = "domingo-llm-it5-v1fix-seed1234"
if VARIANT == "synthonly":
    RUNS = [(n, ds, "synthonly-vllm-seed1234", c, m) for n, ds, _, c, m in RUNS]
    KB_NAME = "synthonly-seed1234"
N_GEN = 100


def norm(c) -> str:
    return " ".join(str(c).split())


def population(d: Path, g: int, st: pd.DataFrame) -> dict[int, list[str]]:
    """Real constraints of every individual of generation g, by individual_idx."""
    if g == 0:
        p = d / "state-initial-population.pkl"
        if not p.is_file():  # gen-0 signatures are never stale
            return {int(r.individual_idx): [norm(c) for c in r.signature.split(";") if c.strip()]
                    for r in st.itertuples()}
    else:
        p = d / f"state-{g - 1:05d}.pkl"
    pop = pickle.load(p.open("rb"))["population"]
    for r in st.itertuples():
        assert pop[int(r.individual_idx)]._sig == r.signature, (d, g, r.individual_idx)
    return {i: [norm(c) for c in ind.constraints] for i, ind in enumerate(pop)}


def curves(ds: str, run: str) -> pd.DataFrame:
    d = REPO / ds / "outputs" / run
    kb = {norm(c) for c in yaml.safe_load((REPO / ds / "config" / "constraints" / f"{KB_NAME}.yaml").read_text())}
    pe = pd.read_csv(d / "population_eval.csv")
    by_pos = pe.groupby(["generation", "individual_idx"]).AUROC.mean()   # mean over the five OOD sets
    by_sig = pe.groupby("signature").AUROC.mean()
    rows = []
    first_seen: dict[frozenset, int] = {}
    for g in range(N_GEN):
        st = pd.read_csv(d / f"stats-{g:05d}.csv")
        real = population(d, g, st)
        for cs in real.values():
            first_seen.setdefault(frozenset(cs), g)
        st["rsize"] = [len(real[int(i)]) for i in st.individual_idx]
        best = st.sort_values(["auroc", "rsize"], ascending=[False, True]).iloc[0]
        idx = int(best.individual_idx)
        sel = set(real[idx])
        kb_in_pop = any(set(cs) == kb for cs in real.values())
        # celeb-a has no state-initial-population.pkl, so population_eval lacks generation 0;
        # its gen-0 rows are keyed by the (never stale) signature
        test = by_pos.get((g, idx), by_sig.get(best.signature) if g == 0 else np.nan)
        rows.append(dict(generation=g, val_auroc=best.auroc * 100, test_auroc=test, size=len(sel),
                         in_final_kb=len(sel & kb), kb_size=len(kb), is_final_kb=sel == kb, final_kb_in_pop=kb_in_pop,
                         oracle_test_max=pe[pe.generation == g].groupby("individual_idx").AUROC.mean().max()))
    c = pd.DataFrame(rows)
    assert c.test_auroc.notna().all(), (ds, c[c.test_auroc.isna()].generation.tolist())
    c["oracle_running_max"] = c.oracle_test_max.cummax()
    # Pareto front of the last generation (val AUROC up, number of constraints down), one row per
    # distinct constraint set, with the generation in which that set first appeared
    st["key"] = [frozenset(real[int(i)]) for i in st.individual_idx]
    st = st.sort_values(["auroc", "rsize"], ascending=[False, True]).drop_duplicates("key")
    front = st[[not ((st.auroc >= r.auroc) & (st.rsize <= r.rsize) & ((st.auroc > r.auroc) | (st.rsize < r.rsize))).any()
                for r in st.itertuples()]]
    pareto = pd.DataFrame(dict(size=front.rsize.values, val_auroc=front.auroc.values * 100,
                               first_gen=[first_seen[k] for k in front.key], is_final_kb=[k == kb for k in front.key]))
    return c, pareto


def err(a):
    return 100.0 - np.asarray(a, dtype=float)


plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{times}", "font.family": "serif",
    "font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
})
fig, ax = plt.subplots(figsize=(4.3, 3.0))  # at 0.9\\linewidth (2.9 in): ~0.68 scale
allc, allp = [], []
for name, ds, run, color, m in RUNS:
    if not (REPO / ds / "outputs" / run / "population_eval.csv").is_file():
        print("missing population_eval.csv:", ds, run)
        continue
    c, pareto = curves(ds, run)
    allc.append(c.assign(dataset=ds))
    allp.append(pareto.assign(dataset=ds))
    ax.plot(c.generation, err(c.test_auroc), color=color, lw=2.0, label=name, zorder=3, drawstyle="steps-post")
    ax.plot(c.generation, err(c.oracle_running_max), color=color, lw=1.0, ls="--", alpha=0.6, zorder=2,
            drawstyle="steps-post")
    # stars on the curve: when each knowledge base of the final Pareto front first appeared
    cy = c.set_index("generation").test_auroc
    gens = pareto.first_gen.values
    ax.plot(gens, err(cy.loc[gens]), "*", color=color, ms=11, mec="k", mew=0.5, zorder=4, clip_on=False)
    for g, k in pareto.first_gen.value_counts().items():
        if k > 1:  # several front members first seen in the same generation
            ax.annotate(rf"$\times{k}$", (g, err([cy.loc[g]])[0]), textcoords="offset points",
                        xytext=(-4, 7), fontsize=9, color=color, ha="right")
    print(f"{name}: test AUROC of best-val individual gen0 {c.test_auroc.iloc[0]:.2f} -> gen99 "
          f"{c.test_auroc.iloc[-1]:.2f} (max {c.test_auroc.max():.2f}); oracle {c.oracle_running_max.iloc[-1]:.2f}; "
          f"final Pareto front: {len(pareto)} KBs, first seen at gens {sorted(pareto.first_gen.tolist())}")
ax.set_yscale("log")
ax.invert_yaxis()                                    # better (smaller error) is up
# log grid on the error: majors at decades (90, 99, 99.9), minors at 2..9 x decade;
# minors at 2x and 5x (98, 95, 99.8, 99.5) are labelled too
ax.yaxis.set_major_locator(LogLocator(base=10))
ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
auroc_lbl = lambda e, _: f"{100 - e:g}"
ax.yaxis.set_major_formatter(FuncFormatter(auroc_lbl))
ax.yaxis.set_minor_formatter(FuncFormatter(
    lambda e, _: auroc_lbl(e, _) if round(e / 10 ** np.floor(np.log10(e) + 1e-9), 6) in (2, 5) else ""))
ax.set_ylim(11.5, 0.12)
ax.set_xlabel(r"Generation")
ax.set_ylabel(r"Test AUROC (\%)")
ax.set_xlim(0, N_GEN - 1)
ax.grid(True, which="major", ls="--", lw=0.6, alpha=0.6)
ax.grid(True, which="minor", axis="y", ls=":", lw=0.5, alpha=0.4)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.3), frameon=False)
fig.tight_layout(pad=0.4)
(OUT / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "figures" / f"convergence{SFX}.pdf", bbox_inches="tight")
fig.savefig(OUT / "figures" / f"convergence{SFX}.png", dpi=200, bbox_inches="tight")
if allc:
    pd.concat(allc).to_csv(OUT / f"convergence{SFX}.csv", index=False)
    pd.concat(allp).to_csv(OUT / f"convergence_pareto{SFX}.csv", index=False)
print("wrote", OUT / "figures" / f"convergence{SFX}.pdf")
