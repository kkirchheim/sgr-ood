"""The Pareto plot of plot_pareto.py with *test* performance (user, 2026-11-03): every distinct KB of the
final population (generation 99) of the textures-v1fix searches, scored on the five OOD test sets by
eval_population.py (scripts/paper/reproduce.sh -> <run>.final-pop/population_eval.csv), mean AUROC over the
test sets. Per sampler:
  solid line   the KBs on the *validation* frontier (what the search hands over), at their test AUROC
  (the frontier by test AUROC itself, hindsight, is only printed and written to the CSV; user: no dashed lines)
  star         the KB the paper reports (highest validation AUROC; extract-best-kb.py's rule)

    python scripts/paper/plot_pareto_test.py  ->  paper-results/figures/pareto_test_<ds>_textures-v1fix.pdf
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "paper-results" / "figures"
OODS = ["Places365", "iNaturalist", "ImageNetO", "FoolingImages", "NINCO"]
RUNS = {
    "celeb-a": [("domingo-vllm-it5-seed1234", "LLM sampler", "#1f77b4", "o"),
                ("domingo-random-qwen-era-it5-seed1234", "Random sampler", "#d62728", "s")],
    "cub200": [("domingo-vllm-it5-seed1234", "LLM sampler", "#1f77b4", "o"),
               ("domingo-random-qwen-era-it5-seed1234", "Random sampler", "#d62728", "s")],
    "rival10": [("domingo-vllm-pop1k-it5-seed1234", "LLM sampler", "#1f77b4", "o"),
                ("domingo-random-pop1k-it5-seed1234", "Random sampler", "#d62728", "s")],
}


def frontier(df: pd.DataFrame, y: str) -> pd.DataFrame:
    """Non-dominated (min size, max y) rows, the best one per size (plot_pareto.py's rule)."""
    pts = df[["size", y]].drop_duplicates()
    keep = [(s, a) for s, a in pts.itertuples(index=False)
            if not any(s2 <= s and a2 >= a and (s2 < s or a2 > a) for s2, a2 in pts.itertuples(index=False))]
    best = {}
    for s, a in keep:
        best[s] = max(best.get(s, -1), a)
    return pd.DataFrame(sorted(best.items()), columns=["size", y])


def load(ds: str, run: str) -> pd.DataFrame | None:
    """One row per distinct KB: size, validation AUROC (stats-00099) and mean test AUROC / FPR95."""
    p = REPO / ds / "outputs" / f"{run}.final-pop" / "population_eval.csv"
    if not p.is_file():
        return None
    ev = pd.read_csv(p)
    ev = ev[ev.dataset.isin(OODS)].drop_duplicates(["signature", "dataset"])
    n = ev.groupby("signature").dataset.nunique()
    assert (n == len(OODS)).all(), f"{p}: KBs without all test sets"
    test = ev.groupby("signature")[["AUROC", "FPR95TPR"]].mean().rename(
        columns={"AUROC": "test_auroc", "FPR95TPR": "test_fpr95"})
    st = pd.read_csv(REPO / ds / "outputs" / run / "stats-00099.csv").drop_duplicates("signature")
    st = st.assign(val_auroc=st.auroc * 100)[["signature", "size", "val_auroc"]]
    df = st.merge(test, left_on="signature", right_index=True, how="inner")
    assert len(df) == len(st), f"{ds}/{run}: {len(st) - len(df)} KBs not evaluated"
    return df


plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{times}", "font.family": "serif",
    "font.size": 13, "axes.labelsize": 14, "legend.fontsize": 11,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
})
OUT.mkdir(parents=True, exist_ok=True)
rows = []
for ds, runs in RUNS.items():
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ys = []  # y-range: the curves (single KBs far below, e.g. 16 % AUROC, stay off-scale)
    for run, disp, c, m in runs:
        df = load(ds, run)
        if df is None:
            print(f"{ds} {disp}: not evaluated yet, left out", file=sys.stderr)
            continue
        vf = frontier(df, "val_auroc")
        # the KB at each validation-frontier point (ties: the best validation, then test, AUROC)
        on_vf = pd.concat([df[(df["size"] == s) & (df.val_auroc == a)].nlargest(1, "test_auroc") for s, a in
                           vf.itertuples(index=False)])
        tf = frontier(df, "test_auroc")
        sel = df.sort_values(["val_auroc", "size"], ascending=[False, True]).iloc[0]  # extract-best-kb.py
        print(f"{ds} {disp}: {len(df)} KBs; val frontier -> test "
              f"{[(int(s), round(t, 2)) for s, t in on_vf[['size', 'test_auroc']].itertuples(index=False)]}; "
              f"test frontier {[(int(s), round(t, 2)) for s, t in tf.itertuples(index=False)]}; "
              f"reported KB size {int(sel['size'])} val {sel.val_auroc:.2f} test {sel.test_auroc:.2f}/{sel.test_fpr95:.2f}")
        rows += [(ds, disp, "val-frontier", int(s), v, t) for s, v, t in
                 on_vf[["size", "val_auroc", "test_auroc"]].itertuples(index=False)]
        rows += [(ds, disp, "test-frontier", int(s), float("nan"), t) for s, t in tf.itertuples(index=False)]
        ax.scatter(df["size"], df.test_auroc, s=14, color=c, alpha=0.25, edgecolors="none", zorder=2)
        ax.plot(on_vf["size"], on_vf.test_auroc, "-" + m, color=c, lw=2.0, ms=6, label=f"{disp}", zorder=3)
        ax.plot([sel["size"]], [sel.test_auroc], "*", color=c, ms=15, mec="k", mew=0.6, zorder=4)
        ys += list(on_vf.test_auroc)
    if ys:
        lo, hi = min(ys), max(ys)
        pad = max(0.15 * (hi - lo), 0.2)
        ax.set_ylim(lo - pad, min(hi + pad, 100.0))
    ax.set_xlabel(r"Number of constraints")
    ax.set_ylabel(r"Test AUROC (\%)")
    ax.grid(True, ls="--", lw=0.6, alpha=0.6)
    ax.legend(loc="lower right")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / f"pareto_test_{ds}_textures-v1fix.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"pareto_test_{ds}_textures-v1fix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
pd.DataFrame(rows, columns=["dataset", "sampler", "curve", "n_constraints", "val_auroc", "test_auroc"]).to_csv(
    OUT.parent / "pareto_test_frontiers_textures-v1fix.csv", index=False)
