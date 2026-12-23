#!/bin/zsh
# Retrained controls of the JF regime (v4_grounded_next/runs/jf_controls/PROTOCOL.md, locked 23/12/2026):
# flag, placebo, grid on folds 0-4, seed 42. Never two V4 trainings at once. Restartable.
set -e
LANE=jfctrl
source /Users/uyen/Downloads/BONEVQA/yolo_pilot/code/folds_lib.sh
KINDS=(${=KINDS:-flag placebo grid}); FOLDS=(${=FOLDS:-0 1 2 3 4})
L=0.02; SW=$VGDIR/runs/crossfit_yolo_joint_sweep; CP=$VGDIR/runs/jf_controls/proposals
V4TRAIN="scripts\.(train_arm|train_joint)"
{
stamp "start: $KINDS / $FOLDS"
for k in $KINDS; do for f in $FOLDS; do
  if [ $k = flag ]; then P=$SW/r$L/fold_$f/proposals_fold$f.json; BTP=$SW/r$L/btxrd_fold$f/proposals_btxrd_insample.json; OV='{"vg_token_mode": "flag"}'
  else P=$CP/${k}_fold$f.json; BTP=$CP/${k}_btxrd_fold$f.json; OV='{}'; fi
  for x in $P $BTP; do [ -f $x ] || { stamp "missing $x"; exit 3; }; done
  tag=jfctrl_$k/V4-CF_r$L
  if ! trained $tag $f 42; then
    while pgrep -f "$V4TRAIN" > /dev/null; do sleep 60; done
    diskcheck; stamp "train $k fold $f"
    v4 -m scripts.train_joint_ctrl --overrides "$OV" --arm V4-CF --fold $f --seed 42 --tag $tag --device cpu --threads 6 \
      --proposals-file $P --btxrd-vqa $BTQ --btxrd-proposals $BTP > $LOG/train_jfctrl_${k}_f$f.log 2>&1
  fi
  trained $tag $f 42 || { stamp "$k fold $f did not complete"; exit 4; }
  for role in test calibration; do
    if [ ! -f $VGDIR/runs/yolo_ablation/fold_$f/JFctrl_${k}_$role.json ]; then
      v4 -m scripts.eval_arm --name JFctrl_$k --fold $f --role $role --tag $tag --proposals-file $P > $LOG/eval_jfctrl_${k}_f${f}_$role.log 2>&1
    fi
  done
  stamp "$k fold $f done"
done; done
stamp "all done"
} >> $PILOT/logs/jfctrl.log 2>&1
