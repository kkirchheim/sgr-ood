"""Interpretability figure (port, 2026-10-29, of the earlier version of this figure):
this repo's compiler, the config's training defaults (5 L-BFGS iterations + strong Wolfe
instead of 10 fixed steps), outputs under paper-results/. All 22 constraints of
expert-conj-rot are existential, so every phi_i is now 0/1 (motif present), not a count.

Interpretability figures (expert-conj-rot KB, 22 positive-evidence motifs,
max_objects=10). Produces TWO separate figures:
  interp_standard_conjrot_o10.*  -- a standard OOD sample (FoolingImages #9581)
  interp_rotated_conjrot_o10.*   -- a rotated OOD sample (CelebA rot180)
Each: the image with Grounding-DINO detections (left) and the TOP-5 per-constraint
contributions to the outlier GAP vs a typical upright face (right),
  gap_i = -w_i * (phi_i(x) - mean_phi_i^ID).
Above every bar: grounding count n (this sample), the ID-average, and the weight.

The heavy part (train MLN, evaluate phi over the ID test set + the two samples)
is run ONCE and cached to _interp_cache.npz; subsequent plot tweaks load the
cache and never touch the GPU. Delete the .npz to force recomputation."""
import json, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "celeb-a")]
from os.path import join, exists
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
for p in ("HTTP_PROXY","HTTPS_PROXY","http_proxy","https_proxy"): os.environ.pop(p,None)
# INTERP_KB / INTERP_NOBJ (2026-11-04): another Celeb-A KB or O_max; defaults = the paper figure
KBNAME=os.environ.get("INTERP_KB","expert-conj-rot"); NOBJ=int(os.environ.get("INTERP_NOBJ","10")); TOPK=5
ROOT=join(os.environ["SGR_DATA"], "datasets")
DINO=join(os.environ["SGR_DATA"], "celeb-a", "predictions", "dino")
# INTERP_TAG=x: write to paper-results/interp-x/ (2026-11-04: recheck under the current compiler)
TAG=os.environ.get("INTERP_TAG")
OUT=str(REPO / "paper-results" / (f"interp-{TAG}" if TAG else "figures"))
CACHE=str(REPO / "paper-results" / (f"interp-{TAG}/_interp_cache.npz" if TAG else "_interp_cache.npz"))
os.makedirs(os.path.dirname(CACHE),exist_ok=True)
FOOL_K=int(os.environ.get("INTERP_FOOL_K","9581")); ROT_K=3978  # INTERP_FOOL_K: another example (cache per TAG)
SHORT_BY_KB={"expert-conj-rot":["E:face","E:eye","E:hair","E:chin","E:foreh","face@ctr","nose sm@ctr","neck@low",
 "mouth wide","eye wide","ear tall","eye-pair","mouth<eye","mouth<foreh","chin<mouth",
 "nose>mouth","ear|nose","eye in face","mouth in face","chin in face","nose in face","face in head"],
 "domingo-llm-it5-v1fix-seed1234":["E:face med","E:mouth sm@ctr","E:nose sm sq","E:nose sm@ctr",
  "E:eye sm@ctr wide","face<mouth","nose>mouth","A:face !lg !corner","A:face !lg","A:face med",
  "A:face@ctr med","A:eye wide"],
 "domingo-random-it5-v1fix-seed1234":["E:wide","E:mouth","E:med","A:wide","A:wide->sm",
  "A:E y inside & med","A:E y above | sm","A:up_r->earrings","A:lg & med"]}
SHORT=SHORT_BY_KB[KBNAME]

# evo config is cheap and gives the DINO label set used to draw boxes
from hydra import compose, initialize
with initialize(config_path="../../celeb-a/config", version_base="1.2"):
    ev=compose(config_name="evo-mining.yaml")
DINO_LABELS=[str(s) for s in ev.dino_labels]

# ---------------------------------------------------------------- heavy compute
def build_cache():
    import re, torch
    import compiler as orig   # this repo: Domingos semantics
    from preprocess import create_category_value_map
    from shared import load_scene_graph, train_mln_pseudo, build_domain
    from mln import MLN
    DEV="cuda" if torch.cuda.is_available() else "cpu"
    with initialize(config_path="../../celeb-a/config", version_base="1.2"):
        cfg=compose(config_name="test.yaml", overrides=[f"constraints={KBNAME}",f"max_objects={NOBJ}"])
    base=cfg.paths.predictions_dino; cs=list(cfg.constraints)
    assert len(SHORT)==len(cs), (len(SHORT),len(cs))
    aim={k:n for n,k in enumerate(list(cfg.attributes)+list(cfg.relations))}
    comp=orig.ConstraintCompiler(aim, create_category_value_map(list(cfg.classes)), grounding=cfg.mln.get("grounding","leading"))
    fns=[]
    for s in cs:
        nm=re.sub(r"\W","_",s); ns={}; exec(comp.compile(s,nm),{"torch":torch},ns); fns.append(list(ns.values())[0])
    cvm=create_category_value_map(list(cfg.classes))
    # 2026-11-05: same domain as test.py (mln.loss=pseudo flips relation channels over object
    # pairs); the plain range list used before gave weights that differ from the reported model's.
    dom=build_domain(cvm, cfg.attributes, cfg.relations, loss=cfg.mln.loss)
    mln=MLN(constraints=fns,domain=dom); torch.nn.init.constant_(mln.w.data,cfg.mln.init)
    tg=load_scene_graph(cfg.mln.train_on,base,NOBJ)
    train_mln_pseudo(DEV,cfg.mln.lr,cfg.mln.epochs,mln,tg.graph,tg.present,pll_batch_size=10000,
                     line_search_fn=cfg.mln.get("line_search",None))
    mln.to(DEV); w=mln.w.detach().cpu().numpy()
    @torch.no_grad()
    def phimat(g):
        G=g.graph.to(DEV); P=g.present.to(DEV)
        return torch.stack([f(G,P).double().squeeze(1) for f in fns],1).cpu().numpy()
    gid=load_scene_graph("CelebA-test-split-0",base,NOBJ); PHI_id=phimat(gid)
    mean_phi=PHI_id.mean(0); out_id=-(PHI_id*w).sum(1); id_mu,id_sd=out_id.mean(),out_id.std()
    def one(name,K):
        g=load_scene_graph(name,base,NOBJ); PHI=phimat(g)
        P=int(g.present.double().sum(1).numpy()[K]); z=float((-(PHI[K]*w).sum()-id_mu)/id_sd)
        if name=="FoolingImages":  # every sample, for choosing the figure's example (2026-11-04)
            np.savez(CACHE.replace(".npz","_fool_all.npz"), phi=PHI, w=w, mean_phi=mean_phi,
                     present=g.present.double().sum(1).numpy(), present_id=gid.present.double().sum(1).numpy(),
                     phi_id=PHI_id, id_mu=id_mu, id_sd=id_sd)
        return PHI[K], z, P
    phi_f,z_f,P_f=one("FoolingImages",FOOL_K)
    phi_r,z_r,P_r=one("CelebA-rot180-split-0",ROT_K)
    np.savez(CACHE, w=w, mean_phi=mean_phi, phi_f=phi_f, phi_r=phi_r,
             z_f=z_f, z_r=z_r, P_f=P_f, P_r=P_r)
    print("built cache ->",CACHE)
    return np.load(CACHE)

d = np.load(CACHE) if exists(CACHE) else build_cache()
w, mean_phi = d["w"], d["mean_phi"]
phi_f, phi_r = d["phi_f"], d["phi_r"]
z_f, z_r, P_f, P_r = float(d["z_f"]), float(d["z_r"]), int(d["P_f"]), int(d["P_r"])
print(f"loaded weights+stats from {CACHE}  (FoolingImages z={z_f:+.1f}, rot180 z={z_r:+.1f})")

def gap_order(phi):
    gap=-(phi-mean_phi)*w
    top=np.argsort(-np.abs(gap))[:TOPK]
    return gap, top[np.argsort(gap[top])]   # ascending -> OOD-pushers at top of barh

for nm, phi in (("FoolingImages", phi_f), ("rot180", phi_r)):  # every constraint, for choosing the figure
    gap=-(phi-mean_phi)*w
    print(f"-- {nm}: {'constraint':22} {'n':>5} {'avg':>6} {'w':>7} {'gap':>7}")
    for j in np.argsort(-gap): print(f"   {SHORT[j]:36} {phi[j]:5.0f} {mean_phi[j]:6.2f} {w[j]:+7.2f} {gap[j]:+7.2f}")

# --------------------------------------------------------------- image loaders
def fool_img(K):
    from pytorch_ood.dataset.img import FoolingImages
    img=FoolingImages(root=ROOT, download=False)[K][0].convert("RGB")
    rec=json.load(open(join(DINO,"predictions-FoolingImages.json")))[K]; assert rec["index"]==K
    return img,rec
def rot_img(K):
    import torch
    from torch.utils.data import random_split
    from dataset import CelebA, RotatedSubset, rotation_test_subset
    data=CelebA(root=join(ROOT,"celeba"))
    _,_,test_data=random_split(data,[150000,2599,50000],generator=torch.Generator().manual_seed(0))
    rs=RotatedSubset(test_data, rotation_test_subset(len(test_data)), 180)
    img=rs[K][0].convert("RGB")
    rec=json.load(open(join(DINO,"predictions-CelebA-rot180-split-0.json")))[K]; assert rec["index"]==K
    return img,rec
def dets(rec):
    return sorted([p for p in rec["predictions"] if p["score"]>=0.2 and p["label"] in DINO_LABELS],
                  key=lambda p:-p["score"])[:NOBJ]

# ------------------------------------------------------------------- rendering
SFX=("conjrot_o10" if (KBNAME,NOBJ)==("expert-conj-rot",10) else f"{KBNAME}_o{NOBJ}") + (f"_k{FOOL_K}" if FOOL_K!=9581 else "")
STEM_F, STEM_R = f"interp_standard_{SFX}", f"interp_rotated_{SFX}"
# 2026-11-04: drawn at print size (one 3.25 in WACV column, include at width=\linewidth, no
# rescaling), so the font sizes below are the sizes in the paper (7 pt, like the other figures).
# Fonts as in the paper: Times text (wacv.sty loads `times`), Computer Modern math.
plt.rcParams.update({"font.family":"serif","font.serif":["Nimbus Roman","TeX Gyre Termes","DejaVu Serif"],
                     "mathtext.fontset":"cm","pdf.fonttype":3,  # 42 embeds the CFF Nimbus Roman as TrueType -> corrupt PDF
                     "font.size":7,
                     "axes.linewidth":0.5,"xtick.major.width":0.5,"xtick.major.size":2.5,"xtick.major.pad":1.5})
# readable constraint names for the figure (SHORT stays the console label); other KBs fall back to SHORT
LONG_BY_KB={"domingo-llm-it5-v1fix-seed1234":[r"$\exists$ medium face", r"$\exists$ small, centered mouth",
  r"$\exists$ small, square nose", r"$\exists$ small, centered nose", r"$\exists$ small, centered, wide eye",
  r"$\exists$ face below mouth", r"$\exists$ nose above mouth", r"$\forall$ face $\rightarrow$ not large, not top corner",
  r"$\forall$ face $\rightarrow$ not large", r"$\forall$ face $\rightarrow$ medium",
  r"$\forall$ centered face $\rightarrow$ medium", r"$\forall$ eye $\rightarrow$ wide"]}
LONG=LONG_BY_KB.get(KBNAME, SHORT)
# Okabe-Ito (colour-blind safe), readable on dark and light images
COL={"face":"#E69F00","an eye":"#56B4E9","nose":"#009E73","mouth":"#CC79A7","chin":"#0072B2",
     "hair":"#D55E00","forehead":"#F0E442","head":"#999999","neck":"#F0E442","an ear":"#FFFFFF",
     "woman":"#cccccc","man":"#cccccc"}
BOXNAME={"an eye":"eye","an ear":"ear"}
RED="#C0392B"; BLUE="#2c7fb8"; GREY="#555555"
os.makedirs(OUT,exist_ok=True)

def render(img, det, phi, stem):
    from matplotlib.ticker import MultipleLocator
    from matplotlib.transforms import blended_transform_factory
    gap=-(phi-mean_phi)*w
    order=np.argsort(-np.abs(gap))[:TOPK]                  # top-K by |gap|, largest first (top row)
    W,H,IM=3.25,1.55,1.30                                  # inches; IM = image side
    fig=plt.figure(figsize=(W,H))
    def ax_in(x,y,wd,ht): return fig.add_axes([x/W,y/H,wd/W,ht/H])
    # left: image with colour-coded detections, legend below instead of per-box tags
    axi=ax_in(0.0,H-IM,IM,IM); axi.imshow(img); axi.set_axis_off()
    labels=[]
    for p in det:
        x0,y0,x1,y1=p["box"]; c=COL.get(p["label"],"#dddddd")
        axi.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=c,lw=1.0))
        if p["label"] not in labels: labels.append(p["label"])
    axl=ax_in(0.0,0.0,IM,H-IM-0.02); axl.set_axis_off()
    for x,l in zip(np.linspace(0.04,1.0,len(labels)+1)[:-1], labels):
        axl.add_patch(Rectangle((x,0.35),0.06,0.36,fill=False,edgecolor=COL.get(l,"#999"),lw=1.0,transform=axl.transAxes))
        axl.text(x+0.09,0.52,BOXNAME.get(l,l),va="center",ha="left",fontsize=7,transform=axl.transAxes)
    # right: one row per constraint = name (and phi_i, mean, w_i columns) above its Delta_i bar
    X0,BOT=IM+0.10,0.27
    axg=ax_in(X0,BOT,W-X0-0.02,H-BOT-0.02)
    n=len(order)
    for i,j in enumerate(order):
        axg.barh(i+0.16, gap[j], height=0.34, color=RED if gap[j]>0 else BLUE, lw=0)
        axg.text(0, i-0.25, LONG[j], ha="left", va="center", fontsize=7)
    tr=blended_transform_factory(axg.transAxes, axg.transData)
    for x,head,fmt in ((0.70,r"$\varphi_i$",lambda j:f"{phi[j]:.0f}"),
                       (0.86,r"$\bar\varphi_i^{\,\mathrm{ID}}$",lambda j:f"{mean_phi[j]:.2f}"),
                       (1.00,r"$w_i$",lambda j:f"{w[j]:.2f}")):
        axg.text(x,-0.95,head,transform=tr,ha="right",va="center",fontsize=7,color=GREY)
        for i,j in enumerate(order):
            axg.text(x,i-0.25,fmt(j),transform=tr,ha="right",va="center",fontsize=6.5,color=GREY)
    axg.set_ylim(n-0.55,-1.25)
    axg.set_xlim(min(0,gap[order].min()*1.02), max(0,gap[order].max())*1.02)
    if gap[order].min()<0: axg.axvline(0,color="k",lw=0.5)
    axg.set_yticks([])
    for sp in ("top","right","left"): axg.spines[sp].set_visible(False)
    axg.xaxis.set_major_locator(MultipleLocator(1))
    axg.tick_params(axis="x",labelsize=6.5)
    axg.set_xlabel(r"contribution $\Delta_i$ to the outlier score",fontsize=7,labelpad=1.5)
    fig.savefig(join(OUT,stem+".pdf"))                     # no bbox_inches="tight": keep the exact print size
    fig.savefig(join(OUT,stem+".png"),dpi=300)
    plt.close(fig)
    print("wrote",join(OUT,stem+".pdf"))

fimg,frec=fool_img(FOOL_K); render(fimg, dets(frec), phi_f, STEM_F)
rimg,rrec=rot_img(ROT_K);   render(rimg, dets(rrec), phi_r, STEM_R)
