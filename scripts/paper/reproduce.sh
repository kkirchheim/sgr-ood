#!/usr/bin/env bash
# Every run behind the paper's tables and figures, with the run names the table and figure scripts
# read (<dataset>/outputs/<run>/). Reconstructed from the launch scripts of the original runs
# (2026-11-03/04); only machine specifics (GPU placement, queueing, server paths) were dropped.
#
# Usage: scripts/paper/reproduce.sh <step> [gpu]
#   search      KB searches: LLM sampler (needs a vLLM server, see README) and uniform sampler
#   kbs         extract the selected KB of each search into config/constraints/ (skipped where the
#               shipped KB exists: delete it first to use your own search's KB)
#   tests       Table 1, breakdowns, fusion tables, components, backbones, COCO
#   ablations   rotated Celeb-A, O_max sweep, domain-size normalization, perception corruption
#   popeval     test-set evaluation of the search populations (convergence and Pareto figures)
#   tables      paper-results/generated/ from the runs
#   figures     paper-results/figures/ from the runs
#   all         everything in this order
#
# Environment: PY (python, default `python`), VLLM_URL (default http://127.0.0.1:8003/v1),
# N_RANKS (MPI ranks per search, default 8), SGR_DATA (see README).
# Every test run uses test seed 0 (n_seeds=1), as the paper.

set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
STEP="${1:?step, see the header}"
GPU="${2:-0}"
PY="${PY:-python}"
VLLM_URL="${VLLM_URL:-http://127.0.0.1:8003/v1}"
T=scripts/run-domingo-tests.sh
LLM=domingo-llm-it5-v1fix-seed1234
UNI=domingo-random-it5-v1fix-seed1234
DS=(rival10 cub200 celeb-a)
declare -A EXPERT=([rival10]=expert-forall [cub200]=expert-conj [celeb-a]=expert-conj-rot)
# search run names (RIVAL-10's carry pop1k: population 1000, as the other datasets' defaults)
declare -A LLM_RUN=([rival10]=domingo-vllm-pop1k-it5-seed1234 [cub200]=domingo-vllm-it5-seed1234
                    [celeb-a]=domingo-vllm-it5-seed1234 [coco]=domingo-vllm-it5-seed1234)
declare -A UNI_RUN=([rival10]=domingo-random-pop1k-it5-seed1234 [cub200]=domingo-random-qwen-era-it5-seed1234
                    [celeb-a]=domingo-random-qwen-era-it5-seed1234)
export PYTHONPATH="$REPO:${PYTHONPATH:-}" PY

search() {
    # seed 1234, KBs selected on Textures; pll_batch_size only sets memory, not results
    for ds in "${DS[@]}"; do
        RUN_NAME=${LLM_RUN[$ds]} N_RANKS=${N_RANKS:-8} scripts/run-evo-replicate.sh "$ds" vllm 1234 "$GPU" \
            sampler=vllm sampler.vllm_url="$VLLM_URL" objective.dataset=Textures objective.mln.pll_batch_size=2000
        RUN_NAME=${UNI_RUN[$ds]} N_RANKS=${N_RANKS:-6} scripts/run-evo-replicate.sh "$ds" random 1234 "$GPU" \
            objective.dataset=Textures objective.mln.pll_batch_size=2000
    done
    RUN_NAME=${LLM_RUN[coco]} N_RANKS=${N_RANKS:-5} scripts/run-evo-replicate.sh coco vllm 1234 "$GPU" \
        sampler.vllm_url="$VLLM_URL" objective.mln.pll_batch_size=8000
}

kbs() {
    extract() {  # dataset search-run kb
        [ -f "$1/config/constraints/$3.yaml" ] && { echo "keep shipped $1/$3"; return; }
        "$PY" scripts/extract-best-kb.py "$1/outputs/$2" --dataset "$1" --name "$3"
    }
    for ds in "${DS[@]}"; do
        extract "$ds" "${LLM_RUN[$ds]}" $LLM
        extract "$ds" "${UNI_RUN[$ds]}" $UNI
    done
    extract coco "${LLM_RUN[coco]}" $LLM
}

tests() {
    # MODE=full: SGR, every neural baseline and its SGR+X fusion, weighted fusion, components
    for ds in "${DS[@]}"; do
        MODE=full RUN_PREFIX=v1fix-full $T "$GPU" "$ds:$LLM:1" "$ds:$UNI:1" \
            "$ds:$LLM:1:resnet18:backbone=resnet18" "$ds:$LLM:1:vit:backbone=vit"
    done
    MODE=full RUN_PREFIX=v1fix-full $T "$GPU" "cub200:expert-conj:1" "celeb-a:expert-conj-rot:1"
    MODE=full RUN_PREFIX=synthall-full $T "$GPU" "rival10:expert-forall:1"
    $T "$GPU" "coco:$LLM:1"  # MODE=tests, run domingo-test-<kb>
}

ablations() {
    # rotated Celeb-A, O_max=5 (the default max_objects)
    for kb in $LLM expert-conj-rot; do
        MODE=components RUN_PREFIX=synthall-rot $T "$GPU" "celeb-a:$kb:1:o5-std"
        CONFIG_NAME=test-rotated MODE=components RUN_PREFIX=synthall-rot $T "$GPU" "celeb-a:$kb:1:o5-rot"
    done
    # O_max sweep (pll_batch_size scaled down with O_max for memory only)
    omax() {  # run-prefix dataset kb
        for spec in 1:50000 3:50000 5:50000 7:10000 10:2000 20:200; do
            MODE=sgr RUN_PREFIX=$1 $T "$GPU" "$2:$3:1:o${spec%%:*}:max_objects=${spec%%:*},++mln.pll_batch_size=${spec##*:}"
        done
    }
    for ds in "${DS[@]}"; do omax synthall-omax "$ds" $LLM; done
    omax v1fix-omax cub200 expert-conj
    omax v1fix-omax celeb-a expert-conj-rot
    omax domingo-omax rival10 expert-forall
    # domain-size normalization (SGR on counts vs. counts / P**k). No launch script of the original
    # synthall-normmln-* runs survived; this is the configuration the table reads.
    for ds in "${DS[@]}"; do
        MODE=sgr RUN_PREFIX=synthall-normmln $T "$GPU" "$ds:$LLM:1::use_normalized_mln=true"
    done
    # perception corruption of the scene graphs (graphs from scripts/<ds>/preprocess-corrupt.py)
    for ds in "${DS[@]}"; do
        specs=()
        for c in drop-0.10 drop-0.25 drop-0.50 relabel-0.10 relabel-0.25 relabel-0.50 \
                 boxjitter-0.05 boxjitter-0.10 boxjitter-0.20; do
            specs+=("$ds:$LLM:1:$c:corrupt_suffix=$c")
        done
        MODE=components RUN_PREFIX=synthall-corrupt $T "$GPU" "${specs[@]}"
    done
}

popeval() {
    # convergence: every generation of the LLM searches
    for ds in "${DS[@]}"; do scripts/popeval-sharded.sh "$ds" "${LLM_RUN[$ds]}" "$GPU"; done
    # Pareto figure: the final population (state-00098.pkl = the population scored in generation 99)
    for ds in "${DS[@]}"; do
        for run in "${LLM_RUN[$ds]}" "${UNI_RUN[$ds]}"; do
            d=$ds/outputs/$run.final-pop
            mkdir -p "$d" && ln -sfn "$REPO/$ds/outputs/$run/state-00098.pkl" "$d/state-00098.pkl"
            scripts/popeval-sharded.sh "$ds" "$run.final-pop" "$GPU"
        done
    done
}

figures() {
    export MPLBACKEND=Agg
    "$PY" scripts/paper/plot_corruption.py textures-v1fix   # also writes paper-results/perception_corruption_*.csv
    "$PY" scripts/paper/plot_convergence.py                 # also writes paper-results/convergence*_textures-v1fix.csv
    "$PY" scripts/paper/plot_nsweep.py
    "$PY" scripts/paper/plot_pareto_test.py
    INTERP_KB=$LLM INTERP_NOBJ=5 INTERP_FOOL_K=9231 "$PY" scripts/paper/interp_combined.py
}

tables() { "$PY" scripts/paper/make_paper_tables.py; }

case "$STEP" in
    search|kbs|tests|ablations|popeval|tables|figures) "$STEP" ;;
    all) search; kbs; tests; ablations; popeval; figures; tables ;;
    *) sed -n '2,20p' "$0" >&2; exit 2 ;;
esac
