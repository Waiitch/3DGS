#!/usr/bin/env bash
# Stage 1/2/3 runner: one distillation arm + held-out eval.
#
# usage: s2run.sh <scene> <tag> <pool.json> [gpu] [steps] [extra ft_virtual_sh args...]
# prints: RESULT|<scene>|<tag>|PSNR=<p>|wall=<s>|step=<n>
set -o pipefail
export PYTHONPATH=/mnt/home1/wyq/3dgs/gaussian-splatting-original:/mnt/home1/wyq/nanogs-work/gpu5x/official:/mnt/home1/wyq/nanogs-work/kl:/mnt/home1/wyq/nanogs-work/o2gpu5x
export CUDA_DEVICE_ORDER=PCI_BUS_ID
S=/mnt/home1/wyq/nanogs-work/o2gpu5x
M=/mnt/home1/wyq/3dgs/mpl_las/out
PY=/mnt/home1/wyq/nanogs-work/venv/bin/python
EV=/mnt/home1/wyq/nanogs-work/kl/eval_simplified.sh

SN=$1; TAG=$2; POOL=$3; GPU=${4:-0}; STEPS=${5:-1000}
# NB: without this every job silently runs on physical GPU 0 (the harness is
# not GPU-aware), which is what caused the CUDA OOMs and the 5x inflated wall
# times before 2026-12-06 14:00.
export CUDA_VISIBLE_DEVICES=$GPU
shift 5 2>/dev/null || shift $#
EXTRA="$@"

case "$SN" in
  room)     VD=room_vanilla ;;
  drjohnson) VD=drjohnson_vanilla ;;
  truck)    VD=truck_vanilla ;;
  train)    VD=tandt_train_vanilla ;;
  lego)     VD=lego_vanilla2 ;;
  playroom) VD=playroom_vanilla ;;
  garden)   VD=garden_vanilla ;;
  bicycle)  VD=bicycle_vanilla ;;
  counter)  VD=counter_vanilla ;;
  *) echo "UNKNOWN_SCENE $SN"; exit 2 ;;
esac

VAN=$M/$VD/point_cloud/iteration_30000/point_cloud.ply
OUT=$S/out/ab_${SN}.ply
[ -f "$VAN" ] || { echo "MISSING_VANILLA $VAN"; exit 2; }
[ -f "$OUT" ] || { echo "MISSING_COMPRESSED $OUT"; exit 2; }
[ -f "$POOL" ] || { echo "MISSING_POOL $POOL"; exit 2; }

cd "$S" || exit 1
W=/mnt/home1/wyq/shortft/s2_${TAG}_${SN}
rm -rf "$W"; mkdir -p "$W"
T0=$(date +%s)
$PY -u ft_virtual_sh.py --orig "$VAN" --comp "$OUT" --cams "$POOL" \
    --out-dir "$W" --steps $STEPS $EXTRA > /tmp/s2_${TAG}_${SN}.log 2>&1
T1=$(date +%s)
if [ ! -f "$W/sh${STEPS}.ply" ]; then
  echo "FAIL|$SN|$TAG"
  tail -20 /tmp/s2_${TAG}_${SN}.log
  exit 1
fi
P=""
for GG in $GPU 0 2 3; do
  bash $EV "$W/sh${STEPS}.ply" $M/$VD "${TAG}_${SN}" "$GG" > /tmp/s2ev_${TAG}_${SN}.log 2>&1
  P=$(grep -oE '"PSNR": [0-9.]+' /tmp/s2ev_${TAG}_${SN}.log | tail -1 | grep -oE '[0-9.]+')
  [ -n "$P" ] && break
done
[ -n "$P" ] || P=NA
echo "RESULT|$SN|$TAG|PSNR=$P|ft=$((T1-T0))s|pool=$(python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))))" "$POOL" 2>/dev/null)|args=$EXTRA"
