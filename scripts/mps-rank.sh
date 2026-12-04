#!/usr/bin/env bash
# Run one MPI rank as an MPS client of one GPU from MPS_GPUS (comma-separated physical
# indices), picked round-robin by local rank -- the same rule as shared.assign_local_gpu.
# Each GPU needs its own MPS daemon with pipe dir /tmp/mps-$USER-gpu<g>/pipe; a client
# only sees its daemon's GPU, as device 0, so assign_local_gpu then maps every rank to 0.
#
# Usage (from run-evo-replicate.sh): MPS_GPUS=1,2 mpirun -n N scripts/mps-rank.sh python ...
IFS=, read -ra G <<< "$MPS_GPUS"
r="${OMPI_COMM_WORLD_LOCAL_RANK:-${MPI_LOCALRANKID:-${PMI_LOCAL_RANK:-0}}}"
g="${G[$((r % ${#G[@]}))]}"
export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps-$(id -un)-gpu$g/pipe" CUDA_VISIBLE_DEVICES=0
exec "$@"
