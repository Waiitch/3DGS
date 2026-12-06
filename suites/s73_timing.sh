#!/usr/bin/env bash
# Stage-0 pool-build wall clock, COLD vs WARM attribute cache.
#
# COLD = a fresh cache root, so the run must read the teacher .ply itself.
# WARM = the cache built by the preceding cold run is reused.
# Every number is a `--profile`-free end-to-end chain wall from build_pool_fast.
set -o pipefail
export PYTHONPATH=/mnt/home1/wyq/3dgs/gaussian-splatting-original:/mnt/home1/wyq/nanogs-work/gpu5x/official:/mnt/home1/wyq/nanogs-work/kl:/mnt/home1/wyq/nanogs-work/o2gpu5x
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
cd /mnt/home1/wyq/nanogs-work/o2gpu5x || exit 1
PY=/mnt/home1/wyq/nanogs-work/venv/bin/python
run() {  # scene budget mode root
  local sn=$1 nb=$2 mode=$3 root=$4
  $PY -u build_pool_fast.py --scenes "$sn" --budget "$sn=$nb" \
      --cov-mode python --select-mode "$mode" --cache-root "$root" 2>&1 \
    | grep -aoE 'chain wall [0-9.]+' | grep -oE '[0-9.]+'
}
printf "%-10s %-5s %8s %8s\n" scene mode cold warm
for spec in "room:216" "drjohnson:238" "truck:122" "train:122"; do
  sn=${spec%%:*}; nb=${spec##*:}
  for mode in rand lazy; do
    root=/tmp/tt_${sn}_${mode}
    rm -rf $root
    c=$(run $sn $nb $mode $root)
    w=$(run $sn $nb $mode $root)
    w2=$(run $sn $nb $mode $root)
    printf "%-10s %-5s %8s %8s\n" "$sn" "$mode" "$c" "$w"
  done
done
echo TIMING_DONE
