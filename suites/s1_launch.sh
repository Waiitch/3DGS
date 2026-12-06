#!/usr/bin/env bash
# Stage 1 diagnostics launcher (camera_free.md §3).
# Four independent streams, one per GPU, each writing its own log.
#
#   S1-A  convergence steps   : truck/train x {1000*,2000,3000} + cosine LR
#   S1-B  SH band decomposition: truck/train/room x {dc, le1}   (all = * baseline)
#   S1-C  ArmA_RealPose ref    : truck, train @1000  (the "real pose" ceiling)
#   S1-D  coverage statistic A/B: truck, train, room, drjohnson @1000 with the
#         CUDA-rasteriser-filtered pool instead of the centre-projection pool
#
# * the 1000-step "all-band, python-coverage" arm is the published RAND baseline
#   (room 28.2904 / truck 22.3018 / train 18.3810, seed 0) and is not re-run.
set -o pipefail
S=/mnt/home1/wyq/nanogs-work/o2gpu5x
cd $S || exit 1
R=$S/s2run.sh

stream_A() {   # GPU 0
  {
    for sn in truck train; do
      for st in 2000 3000; do
        bash $R $sn "steps${st}" /tmp/randeq_${sn}.json 0 $st --seed 0 --lr-cosine
      done
    done
    echo "STREAM_A_DONE"
  } > /tmp/s1_A.log 2>&1 &
}

stream_B() {   # GPU 2
  {
    for sn in truck train room; do
      for bd in dc le1; do
        bash $R $sn "band_${bd}" /tmp/randeq_${sn}.json 2 1000 --seed 0 --sh-band $bd
      done
    done
    echo "STREAM_B_DONE"
  } > /tmp/s1_B.log 2>&1 &
}

stream_C() {   # GPU 3
  {
    for sn in truck train; do
      bash $R $sn "armA_realPose" /tmp/ablate_realPose_${sn}.json 3 1000 --seed 0
    done
    echo "STREAM_C_DONE"
  } > /tmp/s1_C.log 2>&1 &
}

stream_D() {   # GPU 1 (4080)
  {
    for sn in truck train room drjohnson; do
      [ -f /tmp/s2cuda_rand_${sn}.json ] || continue
      bash $R $sn "covcuda" /tmp/s2cuda_rand_${sn}.json 1 1000 --seed 0
    done
    echo "STREAM_D_DONE"
  } > /tmp/s1_D.log 2>&1 &
}

case "${1:-all}" in
  A) stream_A ;;
  B) stream_B ;;
  C) stream_C ;;
  D) stream_D ;;
  all) stream_A; stream_B; stream_C; stream_D ;;
esac
sleep 2
echo "LAUNCHED"
pgrep -fa "ft_virtual_sh.py" | head -20
