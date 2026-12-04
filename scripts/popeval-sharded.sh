#!/usr/bin/env bash
# Sharded population evaluation of one search: K shard processes (one per GPU in the list,
# GPUs may repeat), each evaluating the distinct KBs whose signature md5 falls into its shard;
# then merge the shard caches into population_eval_cache.json and assemble population_eval.csv
# with one unsharded pass that only reads the cache.
#
# Usage: scripts/popeval-sharded.sh <dataset> <run> <gpu,gpu,...> [hydra overrides...]
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python}"
DS="$1"; RUN="$2"; IFS=, read -ra GPUS <<< "$3"; shift 3
DIR="$REPO/$DS/outputs/$RUN"; K=${#GPUS[@]}
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0 PYTHONPATH="$REPO"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-6}"
mkdir -p "$REPO/$DS/logs"

dev() {  # gpu -> env assignments (MPS client if a daemon runs for it)
    local p="/tmp/mps-$(id -un)-gpu$1/pipe"
    if [ -d "$p" ]; then echo "CUDA_MPS_PIPE_DIRECTORY=$p CUDA_VISIBLE_DEVICES=0"; else echo "CUDA_VISIBLE_DEVICES=$1"; fi
}
pids=()
for i in "${!GPUS[@]}"; do
    env $(dev "${GPUS[$i]}") "$PY" "$REPO/scripts/$DS/eval_population.py" "run_dir=$DIR" device=cuda \
        +n_shards=$K +shard=$i "$@" > "$REPO/$DS/logs/eval_population-$RUN.shard$i.log" 2>&1 &
    pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "$(date '+%F %T') shards done (rc=$rc): $DS/$RUN"

"$PY" - "$DIR" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); main = d / "population_eval_cache.json"
cache = json.loads(main.read_text()) if main.exists() else {}
for f in sorted(d.glob("population_eval_cache.shard*.json")):
    for k, v in json.loads(f.read_text()).items():
        if v is not None or k not in cache:
            cache[k] = v
main.write_text(json.dumps(cache))
print(f"merged cache: {len(cache)} signatures, {sum(v is None for v in cache.values())} failed")
EOF
env $(dev "${GPUS[0]}") "$PY" "$REPO/scripts/$DS/eval_population.py" "run_dir=$DIR" device=cuda "$@" \
    > "$REPO/$DS/logs/eval_population-$RUN.assemble.log" 2>&1
[ -f "$DIR/population_eval.csv" ] && echo "$(date '+%F %T') OK   $DS/$RUN" || echo "$(date '+%F %T') FAIL $DS/$RUN"
