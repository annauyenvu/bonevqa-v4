#!/bin/zsh
# Base on the joint schedule (v4_grounded_next/runs/jf_controls/AMENDMENT_2_BASE_JOINT.md), folds 0-4, seed 42, CPU.
# Never two V4 trainings at once. Restartable: a finished fold is skipped; an unfinished run folder is set aside, not deleted.
set -e
LANE=basejoint
source /Users/uyen/Downloads/BONEVQA/yolo_pilot/code/folds_lib.sh
FOLDS=(${=FOLDS:-0 1 2 3 4}); L=0.02; SW=$VGDIR/runs/crossfit_yolo_joint_sweep; tag=jfctrl_base/V4-CF_r$L
{
stamp "start: $FOLDS"
for f in $FOLDS; do
  P=$SW/r$L/fold_$f/proposals_fold$f.json; BTP=$SW/r$L/btxrd_fold$f/proposals_btxrd_insample.json
  for x in $P $BTP; do [ -f $x ] || { stamp "missing $x"; exit 3; }; done
  if ! trained $tag $f 42; then
    while pgrep -f "scripts\.(train_arm|train_joint|base_joint train)" > /dev/null; do sleep 60; done
    R=$VGDIR/runs/arms/$tag/fold_$f/seed_42
    if [ -d $R ]; then mkdir -p $VGDIR/runs/jf_controls/aborted; mv $R $VGDIR/runs/jf_controls/aborted/base_fold${f}_$(date +%Y%m%d_%H%M%S); fi
    diskcheck; stamp "train fold $f"
    v4 -m scripts.base_joint train --arm V4-CF --fold $f --seed 42 --tag $tag --device cpu --threads 6 \
      --proposals-file $P --btxrd-vqa $BTQ --btxrd-proposals $BTP > $LOG/train_jfctrl_base_f$f.log 2>&1
  fi
  trained $tag $f 42 || { stamp "fold $f did not complete"; exit 4; }
  for role in test calibration model_val; do
    if [ ! -f $VGDIR/runs/yolo_ablation/fold_$f/JFctrl_base_$role.json ]; then
      v4 -m scripts.base_joint eval --name JFctrl_base --fold $f --role $role --tag $tag --proposals-file $P > $LOG/eval_jfctrl_base_f${f}_$role.log 2>&1
    fi
  done
  stamp "fold $f done"
done
stamp "all done"
} >> $PILOT/logs/basejoint.log 2>&1
