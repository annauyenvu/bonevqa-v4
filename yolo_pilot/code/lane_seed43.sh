#!/bin/zsh
# JF with a second training seed (43) on folds 0-4, same recipe and proposals as JF seed 42 (lane_final.sh):
# FracAtlas level 0.02 cross-fitted proposals, BTXRD level 0.02 in-sample proposals for training.
# Tag final_fold<f>_s43/V4-CF_yolojoint_btxrd_r0.02 (a separate tag, because vg.paths.seed_dir prefers seed_42).
# Evaluation: FracAtlas test and calibration (name JF_s43_v4cf_yolojoint_btxrd_r0.02). Never two V4 trainings at once. Restartable.
set -e
LANE=seed43
source /Users/uyen/Downloads/BONEVQA/yolo_pilot/code/folds_lib.sh
FOLDS=(${=FOLDS:-0 1 2 3 4})
L=0.02; S=43
SW=$VGDIR/runs/crossfit_yolo_joint_sweep
NAME=JF_s${S}_v4cf_yolojoint_btxrd_r$L
V4TRAIN="scripts\.(train_arm|train_joint)"
{
stamp "JF seed $S on folds $FOLDS: start"
for f in $FOLDS; do
  P=$SW/r$L/fold_$f/proposals_fold$f.json
  BTP=$SW/r$L/btxrd_fold$f/proposals_btxrd_insample.json
  tag=final_fold${f}_s$S/V4-CF_yolojoint_btxrd_r$L
  for x in $P $BTP; do [ -f $x ] || { stamp "missing $x"; exit 3; }; done
  if ! trained $tag $f $S; then
    while pgrep -f "$V4TRAIN" > /dev/null; do sleep 60; done
    diskcheck; stamp "train $NAME fold $f"
    v4 -m scripts.train_joint --arm V4-CF --fold $f --seed $S --tag $tag --device cpu --threads 6 \
      --proposals-file $P --btxrd-vqa $BTQ --btxrd-proposals $BTP > $LOG/train_seed${S}_f$f.log 2>&1
  fi
  trained $tag $f $S || { stamp "JF seed $S fold $f did not complete"; exit 4; }
  for role in test calibration; do
    if [ ! -f $VGDIR/runs/yolo_ablation/fold_$f/${NAME}_$role.json ]; then
      stamp "eval $NAME fold $f $role"
      v4 -m scripts.eval_arm --name $NAME --fold $f --role $role --tag $tag --proposals-file $P \
        > $LOG/eval_${NAME}_f${f}_$role.log 2>&1
    fi
  done
  stamp "seed $S fold $f done"
done
stamp "JF seed $S: all folds done"
} >> $PILOT/logs/seed43.log 2>&1
