#!/bin/zsh
# JF seed 43: BTXRD evaluation on test (centre 1) and centres 2-3, folds 0-4, then pooled into one test set like seed 42
# (scripts.pooled_btxrd_test.build_fold).  Inference only, same proposal files and locked BTXRD level as JF seed 42
# (lane_final.sh).  Restartable.
set -e
LANE=seed43bt
source /Users/uyen/Downloads/BONEVQA/yolo_pilot/code/folds_lib.sh
L=0.02; S=43
SW=$VGDIR/runs/crossfit_yolo_joint_sweep
BL=$(python3 -I -c "import json,sys; print(json.load(open(sys.argv[1]))['chosen_level'])" $VGDIR/runs/joint/final_btxrd_level.json)
NAME=JF_s${S}_v4cf_yolojoint_btxrd_r$L
{
stamp "JF seed $S BTXRD eval (level $BL): start"
for f in 0 1 2 3 4; do
  tag=final_fold${f}_s$S/V4-CF_yolojoint_btxrd_r$L
  P=$SW/r$L/fold_$f/proposals_fold$f.json
  BTP=$SW/r$BL/btxrd_fold$f/proposals_btxrd_insample.json
  for x in $P $BTP; do [ -f $x ] || { stamp "missing $x"; exit 3; }; done
  trained $tag $f $S || { stamp "missing checkpoint $tag"; exit 4; }
  for role in model_val test external; do
    if [ ! -f $VGDIR/runs/joint/fold_$f/${NAME}_btxrd_$role.json ]; then
      stamp "eval $NAME fold $f BTXRD $role"
      v4 -m scripts.eval_joint --name $NAME --tag $tag --fold $f --role $role --proposals-file $P \
        --btxrd-vqa $BTQ --btxrd-proposals $BTP > $LOG/evaljoint_${NAME}_f${f}_$role.log 2>&1
    fi
  done
done
stamp "pool test + centres 2-3"
v4 -c "
from scripts.pooled_btxrd_test import build_vqa, build_fold
center = build_vqa()
for f in ['0', '1', '2', '3', '4']:
    build_fold(f, ['$NAME'], center)
"
stamp "JF seed $S BTXRD eval: done"
} >> $PILOT/logs/seed43_btxrd.log 2>&1
