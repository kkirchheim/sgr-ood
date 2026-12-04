#!/usr/bin/env bash
# One replicate of the evolutionary knowledge-base search, on one GPU, with its own
# Ollama server that dies with the run.
#
# The override sets below are copied verbatim from the `.hydra/overrides.yaml` of the six
# runs that produced the locked-in knowledge bases, so a replicate differs from them in
# `seed` and in `deterministic_rng` and in nothing else.
#
# Usage:
#   scripts/run-evo-replicate.sh <dataset> <arm> <seed> <gpu> [port] [extra overrides...]
#
#   dataset : celeb-a | cub200 | rival10 | coco (coco: llm/vllm arm only)
#   arm     : llm | vllm | random   (llm starts a dedicated Ollama; vllm uses the locked llm
#                                    overrides with sampler=vllm, i.e. a running vLLM server
#                                    from <ds>/config/sampler/vllm.yaml -- override
#                                    sampler.model / sampler.vllm_url as extra overrides;
#                                    random needs no LLM)
#   seed    : the search RNG seed, e.g. 1235
#   gpu     : physical GPU index (PCI bus order); Ollama and the MLN share it. A comma-
#             separated list (e.g. 1,2) spreads the ranks round-robin over those GPUs; with
#             an MPS daemon on every listed GPU, each rank becomes a client of its own GPU's
#             daemon (scripts/mps-rank.sh). Ollama, if any, runs on the first one.
#   port    : Ollama port, default 11490 + first gpu
#
# Environment:
#   NUM_PARALLEL   Ollama concurrent slots, default 1 (determinism; 2 is faster)
#   N_RANKS        MPI ranks, default 2 = 1 master + 1 worker. The locked runs used 3, but
#                  without MPS both workers share this one GPU and time-slice it, and two
#                  workers give less throughput than one. With an
#                  MPS daemon for the GPU (see below) more workers do pay off: rival10, 5
#                  L-BFGS iterations, 1/2/4 workers = 6.6/11.9/16.7 evals/s. With
#                  deterministic_rng=true the worker count should not change the result.
#   CONDA_ENV      conda environment to activate before mpirun (default: none, use PATH)
#   OLLAMA_MODELS  Ollama model directory (default ~/.ollama/models)
#   RUN_NAME       override the derived output-directory name
#   DRY_RUN=1      print what would happen and exit

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OLLAMA_MODELS_DIR="${OLLAMA_MODELS:-$HOME/.ollama/models}"
MODEL="qwen3:8b"

usage() { sed -n '2,31p' "$0" >&2; exit 2; }
[ $# -ge 4 ] || usage

DATASET="$1"; ARM="$2"; SEED="$3"; GPU="$4"; shift 4
PORT="${1:-}"
IFS=, read -ra GPUS <<< "$GPU"
if [[ "$PORT" =~ ^[0-9]+$ ]]; then shift; else PORT=$((11490 + GPUS[0])); fi
EXTRA=("$@")

NUM_PARALLEL="${NUM_PARALLEL:-1}"
N_RANKS="${N_RANKS:-2}"

# --- per-dataset, per-arm overrides: verbatim from the locked runs -------------------
LOOKUP_ARM="$ARM"; [ "$ARM" = vllm ] && LOOKUP_ARM=llm
case "$DATASET/$LOOKUP_ARM" in
  celeb-a/llm)
    BASE_RUN="celeba-nex2-qwen8b-o5-batch-div10"
    # celeb-a's evo-mining.yaml already defaults to `sampler: llm`, so the locked run
    # carried no `sampler=llm` override. Kept identical here.
    OVERRIDES=(sampler.model="$MODEL" sampler.think=false sampler.batch_sampling=true
               sampler.n_examples=2 max_objects=5) ;;
  cub200/llm)
    BASE_RUN="cub200-nex2-qwen8b-o5-batch-div10"
    OVERRIDES=(sampler=llm sampler.model="$MODEL" sampler.think=false
               sampler.batch_sampling=true sampler.n_examples=2 max_objects=5) ;;
  rival10/llm)
    BASE_RUN="rival10-nex2-qwen8b-o5-batch-div10-pop1k"
    # population_size=1000 is NOT redundant: rival10's evo-mining.yaml still defaults to 100,
    # which is why both locked rival10 runs pass it and carry "pop1k" in their names.
    OVERRIDES=(sampler=llm sampler.model="$MODEL" sampler.think=false
               sampler.batch_sampling=true sampler.n_examples=2 max_objects=5
               population_size=1000) ;;
  coco/llm)
    BASE_RUN="coco-nex1-qwen8b-pop100"
    # verbatim from coco/outputs/coco-nex1-qwen8b-pop100/.hydra/overrides.yaml; coco's
    # evo-mining.yaml defaults to `sampler: llm` (like celeb-a), so no sampler=llm override
    OVERRIDES=(sampler.model="$MODEL" sampler.think=false sampler.batch_sampling=true
               sampler.n_examples=1 population_size=100) ;;
  celeb-a/random)
    BASE_RUN="random-qwen-era"
    OVERRIDES=(sampler=random +sampler.init_number_constraints=10) ;;
  cub200/random)
    BASE_RUN="random-qwen-era"
    OVERRIDES=(sampler=random +sampler.init_number_constraints=10) ;;
  rival10/random)
    BASE_RUN="random-pop1k"
    OVERRIDES=(sampler=random +sampler.init_number_constraints=10
               population_size=1000 max_objects=5) ;;
  *) echo "ERROR: unknown dataset/arm '$DATASET/$ARM'" >&2; usage ;;
esac

if [ "$ARM" = vllm ]; then
    # the locked llm overrides, with the Ollama sampler/model replaced by sampler=vllm
    # an extra sampler=<group option> (e.g. vllm-relational) replaces sampler=vllm
    KEEP=(sampler=vllm)
    for o in "${EXTRA[@]}"; do case "$o" in sampler=*) KEEP=() ;; esac; done
    for o in "${OVERRIDES[@]}"; do
        case "$o" in sampler=llm|sampler.model=*) ;; *) KEEP+=("$o") ;; esac
    done
    OVERRIDES=("${KEEP[@]}")
    BASE_RUN="$BASE_RUN-vllm"
    VLLM_URL="http://127.0.0.1:8003/v1"   # vllm.yaml default; an extra override wins
    for o in "${EXTRA[@]}"; do case "$o" in sampler.vllm_url=*) VLLM_URL="${o#*=}" ;; esac; done
fi

RUN_NAME="${RUN_NAME:-${BASE_RUN}-seed${SEED}}"
OUT_DIR="$REPO/$DATASET/outputs/$RUN_NAME"
LOG_DIR="$REPO/$DATASET/logs"
LOG="$LOG_DIR/evo-$RUN_NAME.log"
ALL_OVERRIDES=(seed="$SEED" deterministic_rng=true "${OVERRIDES[@]}" "${EXTRA[@]}")

echo "dataset=$DATASET arm=$ARM seed=$SEED gpu=$GPU port=$PORT ranks=$N_RANKS parallel=$NUM_PARALLEL"
echo "run=$RUN_NAME -> $OUT_DIR"
echo "overrides: ${ALL_OVERRIDES[*]}"

# --- refuse to clobber, refuse to share a GPU with someone else ----------------------
if [ -d "$OUT_DIR" ]; then
    echo "ERROR: $OUT_DIR already exists; pick another RUN_NAME or move it aside" >&2
    exit 1
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
for g in "${GPUS[@]}"; do
    GPU_UUID="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader \
                | awk -F', *' -v g="$g" '$1==g {print $2}')"
    [ -n "$GPU_UUID" ] || { echo "ERROR: no GPU with index $g" >&2; exit 1; }
    FOREIGN="$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader \
               | awk -F', *' -v u="$GPU_UUID" '$2==u {print $1}' \
               | xargs -r -I{} ps -o user= -p {} | sort -u | grep -v "^$(id -un)$" || true)"
    if [ -n "$FOREIGN" ]; then
        echo "ERROR: GPU $g is in use by: $FOREIGN -- refusing to share" >&2
        exit 1
    fi
done

[ "${DRY_RUN:-0}" = "1" ] && { echo "DRY_RUN: stopping here"; exit 0; }
mkdir -p "$LOG_DIR"

# --- dedicated Ollama, torn down on exit --------------------------------------------
OLLAMA_PID=""
cleanup() {
    local rc=$?
    if [ -n "$OLLAMA_PID" ]; then
        echo "stopping $MODEL and Ollama (pid $OLLAMA_PID, port $PORT)"
        OLLAMA_HOST="127.0.0.1:$PORT" ollama stop "$MODEL" >/dev/null 2>&1 || true
        kill "$OLLAMA_PID" 2>/dev/null || true
        wait "$OLLAMA_PID" 2>/dev/null || true
    fi
    exit $rc
}
trap cleanup EXIT INT TERM

if [ "$ARM" = vllm ]; then
    curl -fsS --noproxy '*' "${VLLM_URL%/v1}/health" >/dev/null \
        || { echo "ERROR: no vLLM server at $VLLM_URL" >&2; exit 1; }
    echo "using vLLM at $VLLM_URL"
elif [ "$ARM" = "llm" ]; then
    echo "starting Ollama on GPU $GPU, port $PORT"
    CUDA_VISIBLE_DEVICES="${GPUS[0]}" \
    OLLAMA_HOST="127.0.0.1:$PORT" \
    OLLAMA_MODELS="$OLLAMA_MODELS_DIR" \
    OLLAMA_NUM_PARALLEL="$NUM_PARALLEL" \
    OLLAMA_CONTEXT_LENGTH=8192 \
    OLLAMA_KEEP_ALIVE=24h \
    OLLAMA_FLASH_ATTENTION=1 \
        ollama serve >> "$LOG_DIR/ollama-$RUN_NAME.log" 2>&1 &
    OLLAMA_PID=$!

    for _ in $(seq 60); do
        if curl -fsS --noproxy '*' "http://127.0.0.1:$PORT/api/tags" >/dev/null 2>&1; then
            echo "Ollama ready (pid $OLLAMA_PID)"; break
        fi
        kill -0 "$OLLAMA_PID" 2>/dev/null || { echo "ERROR: Ollama died; see $LOG_DIR/ollama-$RUN_NAME.log" >&2; exit 1; }
        sleep 2
    done
    curl -fsS --noproxy '*' "http://127.0.0.1:$PORT/api/tags" >/dev/null \
        || { echo "ERROR: Ollama did not come up within 120s" >&2; exit 1; }
    export OLLAMA_HOST="127.0.0.1:$PORT"
fi

# --- the search ---------------------------------------------------------------------
# Proxy vars would route the local Ollama call through the corporate proxy (as in run-evo.sh).
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY no_proxy

# RandomSubsetCrossover ends with `child.constraints = list(set(...))`, so the child's
# constraint order depends on string hashing, which Python randomises per process. Mutation
# then deletes `constraints[random.randrange(...)]` -- the same index into a differently
# ordered list, i.e. a different constraint. Pinning the hash seed removes that.
export PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES="$GPU"
# With an MPS daemon for this GPU (started with CUDA_VISIBLE_DEVICES=<gpu> and
# CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-$USER-gpu<gpu>/pipe), the workers run as MPS clients and
# overlap their kernels instead of time-slicing. Clients only see the daemon's GPU, as device 0.
RANK_WRAPPER=()
MPS_MISSING=0
mps_alive() {  # a pipe dir (even its control socket) outlives "quit"; ask the daemon
    echo get_server_list | CUDA_MPS_PIPE_DIRECTORY="$1" timeout 5 nvidia-cuda-mps-control >/dev/null 2>&1
}
for g in "${GPUS[@]}"; do mps_alive "/tmp/mps-$(id -un)-gpu$g/pipe" || MPS_MISSING=1; done
if [ "$MPS_MISSING" = 0 ] && [ "${#GPUS[@]}" -eq 1 ]; then
    MPS_PIPE="/tmp/mps-$(id -un)-gpu$GPU/pipe"
    export CUDA_MPS_PIPE_DIRECTORY="$MPS_PIPE" CUDA_VISIBLE_DEVICES=0
    echo "MPS client of $MPS_PIPE" | tee -a "$LOG"
elif [ "$MPS_MISSING" = 0 ]; then
    # one daemon per GPU, so each rank must pick its pipe before CUDA starts
    export MPS_GPUS="$GPU"
    RANK_WRAPPER=("$REPO/scripts/mps-rank.sh")
    echo "MPS clients of GPUs $GPU, round-robin by local rank" | tee -a "$LOG"
elif [ "${#GPUS[@]}" -gt 1 ]; then
    echo "ranks round-robin over GPUs $GPU without MPS" | tee -a "$LOG"
fi
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export SLURM_JOB_ID="$RUN_NAME"   # hydra's run.dir is ./outputs/${oc.env:SLURM_JOB_ID}/

# mpirun's ranks need the environment's python on PATH: activate CONDA_ENV if given,
# otherwise use the python already on PATH
if [ -n "${CONDA_ENV:-}" ]; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
fi

cd "$REPO/$DATASET"
echo "launching: mpirun -n $N_RANKS python evo-mining.py ${ALL_OVERRIDES[*]}" | tee -a "$LOG"
mpirun -n "$N_RANKS" "${RANK_WRAPPER[@]}" python evo-mining.py "${ALL_OVERRIDES[@]}" >> "$LOG" 2>&1
echo "done: $RUN_NAME" | tee -a "$LOG"
