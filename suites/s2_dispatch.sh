#!/usr/bin/env bash
# Slot-owned dispatcher: worker i owns one GPU and runs its assigned jobs
# SERIALLY, so two jobs can never share a card (the previous `xargs -P` version
# let waves blur together and two evals collided on GPU 0 -> CUDA OOM).
#
#   usage: s2_dispatch.sh <jobfile> <gpu> [gpu ...]
# Job line: "<scene> <tag> <pool> <gpu_ignored> <steps> [ft args...]"
# The GPU field in the file is ignored; the slot GPU is used instead.
S=/mnt/home1/wyq/nanogs-work/o2gpu5x
R=$S/s2run.sh
JOB=${1:?jobfile}; shift
GPUS=("$@")
N=${#GPUS[@]}
cd $S || exit 1
mapfile -t LINES < <(grep -v '^[[:space:]]*#' "$JOB" | grep -v '^[[:space:]]*$')
echo "dispatch: ${#LINES[@]} jobs over GPUs ${GPUS[*]}"
for ((i = 0; i < N; i++)); do
  (
    for ((j = i; j < ${#LINES[@]}; j += N)); do
      line="${LINES[$j]}"
      read -r sn tag pool _gpu steps rest <<< "$line"
      echo "--- slot$i/gpu${GPUS[$i]} $sn $tag"
      bash "$R" "$sn" "$tag" "$pool" "${GPUS[$i]}" "$steps" $rest
    done
  ) &
done
wait
echo "DISPATCH_DONE"
