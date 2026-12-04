"""Fig. 3b under Domingos semantics: SGR AUROC vs O_max (mean over the five OOD test sets),
left panel new LLM KB, right panel expert KB. Port of
the earlier O_max figure (same style), reading the runs of
scripts/paper/reproduce.sh: <ds>/outputs/<prefix>-omax-<kb>-o<n>/results.csv.

Run: python scripts/paper/plot_nsweep.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "paper-results" / "figures"
NS = [1, 3, 5, 7, 10, 20]
DATASETS = [("celeb-a", "CelebA", "#1f77b4", "o"), ("cub200", "CUB-200", "#d62728", "s"),
            ("rival10", "RIVAL10", "#2ca02c", "^")]
KB = {"LLM KB": lambda ds: "domingo-llm-it5-seed1234",
      "Expert KB": lambda ds: "expert-conj-rot" if ds == "celeb-a" else "expert-conj"}
import os
VARIANT = os.environ.get("PAPER_VARIANT", "textures-v1fix")  # "synthonly": KBs searched on SynthOnlyDistorted
SFX = f"_{VARIANT}" if VARIANT else ""
if VARIANT == "synthonly":
    KB["LLM KB"] = lambda ds: "synthonly-seed1234"
elif VARIANT == "synthnoadd":
    KB["LLM KB"] = lambda ds: "synthnoadd-mix-seed1234"
    KB["Expert KB"] = lambda ds: {"celeb-a": "expert-conj-rot", "rival10": "expert-forall"}.get(ds, "expert-conj")
elif VARIANT == "textures-v1fix":  # 2026-11-03 reruns, searched on Textures; expert KBs as synthnoadd
    KB["LLM KB"] = lambda ds: "domingo-llm-it5-v1fix-seed1234"
    KB["Expert KB"] = lambda ds: {"celeb-a": "expert-conj-rot", "rival10": "expert-forall"}.get(ds, "expert-conj")


def auroc(ds, kb, n):
    pre = "synthall-omax" if VARIANT and not kb.startswith("expert") else "domingo-omax"
    if VARIANT == "textures-v1fix" and kb in ("expert-conj", "expert-conj-rot"):
        pre = "v1fix-omax"  # 2026-11-04 fixed-PLL reruns (domingo-omax-* used pseudo-legacy)
    p = REPO / ds / "outputs" / f"{pre}-{kb}-o{n}" / "results.csv"
    if not p.is_file():
        return np.nan
    d = pd.read_csv(p, index_col=0)
    return d[(d.Method == "SGR") & (d.Seed == 0)].AUROC.mean()


plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{times}", "font.family": "serif",
    "font.size": 13, "axes.labelsize": 14, "legend.fontsize": 12,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
})
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
for ax, (title, kbf) in zip(axes, KB.items()):
    for ds, disp, c, m in DATASETS:
        ys = [auroc(ds, kbf(ds), n) for n in NS]
        print(f"[{title}] {disp:9}", [f"{v:.1f}" for v in ys])
        ax.plot(NS, ys, "-" + m, color=c, lw=2.0, ms=6, label=disp)
    ax.set_title(title)
    ax.set_xlabel(r"Max.\ objects per image $O_{\max}$")
    ax.set_xticks(NS)
    ax.set_xlim(0.5, 20.5)
    ax.grid(True, ls="--", lw=0.6, alpha=0.6)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel(r"AUROC (\%)")
axes[0].legend(loc="lower right")
fig.tight_layout(pad=0.4)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / f"nsweep_datasets_combined{SFX}.pdf", bbox_inches="tight")
fig.savefig(OUT / f"nsweep_datasets_combined{SFX}.png", dpi=200, bbox_inches="tight")
print("wrote", OUT / f"nsweep_datasets_combined{SFX}.pdf")
