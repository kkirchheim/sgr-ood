#!/usr/bin/env bash
# Held-out tests of knowledge bases under the config defaults (Domingos semantics, 5 L-BFGS
# iterations + strong_wolfe). One sequential queue on one GPU; as an MPS client if a daemon
# runs for that GPU.
#
# Usage: scripts/run-domingo-tests.sh <gpu> <dataset>:<kb>[:<n_seeds>[:<tag>[:<override,...>]]] ...
#   n_seeds defaults to 10 on celeb-a (perception retrained per seed), 1 elsewhere.
#   tag is appended to the run name (e.g. o10); overrides are extra Hydra overrides,
#   comma-separated (e.g. max_objects=10,++mln.pll_batch_size=50000).
#   Output: <dataset>/outputs/$RUN_PREFIX-<kb>[-<tag>]/ (RUN_PREFIX defaults to domingo-test);
#   a finished one (results.csv) is skipped.
#
# MODE selects the detector set:
#   tests (default) SGR, SGR+ViM (all fusion rules), GraphKNN(+ViM), AtomFreq (MLN-features)(+ViM)
#   full            everything in `tests`, plus every neural baseline and its SGR+X fusion,
#                   weighted SGR+ViM fusion, and the Table 2 components (unary-/relations-only,
#                   object count, object and relation frequency)
#   sgr             SGR only
#   components      SGR, unary-only, relations-only, object count
# CONFIG_NAME selects the Hydra config (default test), e.g. test-rotated.

set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python}"
[ $# -ge 2 ] || { sed -n '2,24p' "$0" >&2; exit 2; }
GPU="$1"; shift
MODE="${MODE:-tests}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" PYTHONHASHSEED=0
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
# torch/BLAS default to one thread per core (128); several queues side by side then
# oversubscribe the CPU (load ~250 with six test.py processes on 2026-10-29)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-16}"
mps_alive() {  # a pipe dir (even its control socket) outlives "quit"; ask the daemon
    echo get_server_list | CUDA_MPS_PIPE_DIRECTORY="$1" timeout 5 nvidia-cuda-mps-control >/dev/null 2>&1
}
PIPE="/tmp/mps-$(id -un)-gpu$GPU/pipe"
mps_alive "$PIPE" && export CUDA_MPS_PIPE_DIRECTORY="$PIPE" CUDA_VISIBLE_DEVICES=0
mkdir -p "$REPO/logs"

case "$MODE" in
    tests) FLAGS=(use_baselines=false +use_vim=true use_graph_knn=true use_atom_freq_mln_features=true) ;;
    full)  FLAGS=(use_baselines=true use_graph_knn=true use_atom_freq_mln_features=true
                  +use_weighted_fusion=true use_unary_only_mln=true use_relations_only_mln=true
                  use_object_count=true use_object_freq=true use_relation_freq=true) ;;
    sgr)   FLAGS=(use_baselines=false) ;;
    components) FLAGS=(use_baselines=false use_unary_only_mln=true use_relations_only_mln=true
                       use_object_count=true) ;;
    *) echo "unknown MODE '$MODE'" >&2; exit 2 ;;
esac

rc=0
for spec in "$@"; do
    IFS=: read -r DS KB NSEEDS TAG OVR <<< "$spec"
    [ -n "${NSEEDS:-}" ] || { [ "$DS" = celeb-a ] && NSEEDS=10 || NSEEDS=1; }
    RUN="${RUN_PREFIX:-domingo-test}-$KB${TAG:+-$TAG}"
    OUT="$REPO/$DS/outputs/$RUN"
    if [ -f "$OUT/results.csv" ]; then echo "skip $DS/$RUN (done)"; continue; fi
    # another queue on the same run list may be working on it already
    mkdir -p "$OUT"
    if ! mkdir "$OUT/.running" 2>/dev/null; then echo "skip $DS/$RUN (running elsewhere)"; continue; fi
    ARGS=(constraints="$KB" n_seeds="$NSEEDS" device=cuda hydra.run.dir="outputs/$RUN" "${FLAGS[@]}")
    # rival10 defaults use_unary_only_mln to true; switch it off unless the mode asks for it
    if [ "$DS" = rival10 ] && [[ " ${FLAGS[*]} " != *" use_unary_only_mln=true "* ]]; then
        ARGS+=(use_unary_only_mln=false)
    fi
    [ -n "${OVR:-}" ] && { IFS=, read -ra EXTRA <<< "$OVR"; ARGS+=("${EXTRA[@]}"); }
    echo "$(date '+%F %T') start $DS/$RUN"
    (cd "$REPO/$DS" && "$PY" test.py --config-name "${CONFIG_NAME:-test}" "${ARGS[@]}" \
        > "$REPO/logs/$RUN-$DS.log" 2>&1)
    # test.py catches exceptions and still exits 0, so success means a results.csv
    if [ -f "$OUT/results.csv" ]; then
        echo "$(date '+%F %T') OK   $DS/$RUN"
    else
        echo "$(date '+%F %T') FAIL $DS/$RUN -- logs/$RUN-$DS.log" >&2; rc=1
    fi
    rmdir "$OUT/.running"
done
exit $rc
