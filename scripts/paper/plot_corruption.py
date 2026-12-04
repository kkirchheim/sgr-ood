"""Appendix "Robustness to Perception Errors" under Domingos semantics. Same figure as
the earlier perception-corruption figure (rows = datasets, columns =
corruption type, lines = full / unary-only / relational-only, error bars = SEM over the five
OOD sets, as in the paper), built from the runs of scripts/paper/reproduce.sh (corruption step):
severity 0 = <ds>/outputs/domingo-full-<kb>/, else domingo-corrupt-<kb>-<mode>-<severity>/.

Run: python scripts/paper/plot_corruption.py [textures-v1fix]   (the paper; the other names are earlier drafts)
Where the runs are absent (e.g. locally), the figure is redrawn from paper-results/perception_corruption<SFX>.csv.
(the new LLM KBs of Celeb-A and RIVAL-10 have no relational constraint, hence the expert variant)
"""
from pathlib import Path

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "paper-results"
WHICH = sys.argv[1] if len(sys.argv) > 1 else "textures-v1fix"
KBS = {"llm": {d: "domingo-llm-it5-seed1234" for d in ("celeb-a", "cub200", "rival10")},
       "expert": {"celeb-a": "expert-conj-rot", "cub200": "expert-conj", "rival10": "expert-conj"},
       "synthonly": {d: "synthonly-seed1234" for d in ("celeb-a", "cub200", "rival10")},
       "textures-v1fix": {d: "domingo-llm-it5-v1fix-seed1234" for d in ("celeb-a", "cub200", "rival10")}}[WHICH]
SUFFIX = "" if WHICH == "llm" else f"_{WHICH}"
DATASETS = [("celeb-a", "Celeb-A"), ("cub200", "CUB-200"), ("rival10", "RIVAL10")]
MODES = [("drop", "Drop", [0.10, 0.25, 0.50]), ("relabel", "Relabel", [0.10, 0.25, 0.50]),
         ("boxjitter", "Box jitter", [0.05, 0.10, 0.20])]
COMPONENTS = [("SGR", "Full", "#1f77b4", "o"), ("MLN (unary-only)", "Unary-only", "#ff7f0e", "s"),
              ("MLN (relations-only)", "Relational-only", "#2ca02c", "^")]

rows = []
have_runs = (REPO / "rival10" / "outputs").is_dir()
for ds, _ in (DATASETS if have_runs else []):
    for mode, _, sevs in MODES:
        for sev in [0.0] + sevs:
            kb = KBS[ds]
            pre = "synthall" if WHICH in ("synthonly", "textures-v1fix") else "domingo"
            full = f"v1fix-full-{kb}" if WHICH == "textures-v1fix" else f"{pre}-full-{kb}"  # Table 1's run
            run = full if sev == 0 else f"{pre}-corrupt-{kb}-{mode}-{sev:.2f}"
            p = REPO / ds / "outputs" / run / "results.csv"
            if not p.is_file():
                print("missing", ds, run); continue
            d = pd.read_csv(p, index_col=0)
            for comp, *_ in COMPONENTS:
                a = d[d.Method == comp].AUROC
                f = d[d.Method == comp].FPR95TPR
                rows.append(dict(dataset=ds, mode=mode, severity=sev, component=comp,
                                 auroc_mean=a.mean(), auroc_sem=a.sem(), fpr95_mean=f.mean()))
OUT.mkdir(exist_ok=True)
if have_runs:
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"perception_corruption{SUFFIX}.csv", index=False)
else:
    df = pd.read_csv(OUT / f"perception_corruption{SUFFIX}.csv")

# paper style (as plot_convergence.py / plot_nsweep.py); 9.5 in wide at \textwidth (6.9 in) -> ~0.73 scale
plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{times}", "font.family": "serif",
    "font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 12,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
})
fig, axes = plt.subplots(3, 3, figsize=(9.5, 5.6), sharex="col")
for r, (ds, ds_disp) in enumerate(DATASETS):
    for c, (mode, mode_disp, _) in enumerate(MODES):
        ax = axes[r, c]
        sub = df[(df.dataset == ds) & (df["mode"] == mode)].sort_values("severity")
        for comp, disp, col, m in COMPONENTS:
            cs = sub[sub.component == comp]
            if ((cs.auroc_mean == 50.0) & (cs.auroc_sem == 0)).all():
                continue  # component without constraints (Celeb-A synthonly: no unary ones): undefined
            ax.errorbar(cs.severity, cs.auroc_mean, yerr=cs.auroc_sem, fmt="-" + m, color=col,
                        lw=1.8, ms=5, capsize=2, label=disp)
        ax.grid(True, ls="--", lw=0.6, alpha=0.6)
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        for s_ in ["top", "right"]:
            ax.spines[s_].set_visible(False)
        if r == 0:
            ax.set_title(mode_disp)
        if c == 0:
            ax.set_ylabel(ds_disp)
        if r == 2:
            ax.set_xlabel(r"$p$" if mode in ("drop", "relabel") else r"$\sigma$")
fig.supylabel(r"AUROC (\%)", fontsize=14, x=0.0)
# one shared legend above the grid, from a panel that shows all three components
h, l = axes[1 if WHICH == "synthonly" else 0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
fig.tight_layout(pad=0.4, h_pad=0.6, w_pad=1.0)
(OUT / "figures").mkdir(exist_ok=True)
fig.savefig(OUT / "figures" / f"perception_corruption{SUFFIX}.pdf", bbox_inches="tight")
fig.savefig(OUT / "figures" / f"perception_corruption{SUFFIX}.png", dpi=200, bbox_inches="tight")
print(df.pivot_table(index=["dataset", "component"], columns=["mode", "severity"], values="auroc_mean").round(1).to_string())
