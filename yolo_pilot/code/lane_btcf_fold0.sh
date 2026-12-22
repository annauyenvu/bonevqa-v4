#!/bin/zsh
# BTXRD cross-fitting test on fold 0 (15/12/2026).
#   JFcf = JF recipe (V4-CF, joint YOLOv8 proposals at level 0.02, BTXRD QA, seed 42, CPU) but the TRAIN proposals come
#   from 3 new inner detectors cfjx{k} that are cross-fitted over FracAtlas TRAIN AND BTXRD TRAIN
#   (code/btxrd_cf_split.py), so BTXRD TRAIN proposals are out-of-fold, as FracAtlas TRAIN proposals already were.
#   Held-out roles are untouched: same outer detector, same files (BTXRD inference level 0.10, locked on 21/11).
# Steps: 3 x (train cfjx<k> on MPS, predict its held-out images + both val sets), proposal files, train JFcf, evals,
#   comparisons JFcf vs JF (fold 0, FracAtlas test, BTXRD pooled test) and the seed reference JF seed 43 vs JF.
# Restartable: every step is skipped when its output exists.  One training at a time.
set -e
LANE=btcf
source /Users/uyen/Downloads/BONEVQA/yolo_pilot/code/folds_lib.sh
QLOG=$PILOT/logs/btcf_fold0.log
f=0
DS=datasets/fa_fold0
SW=$VGDIR/runs/crossfit_yolo_joint_sweep
NEW=$VGDIR/runs/crossfit_yolo_joint_btcf/r0.02
P=$NEW/fold_0/proposals_fold0.json
BTP_TRAIN=$NEW/btxrd_fold0/proposals_btxrd.json
BTP_INF=$SW/r0.10/btxrd_fold0/proposals_btxrd_insample.json      # locked inference level (final_btxrd_level.json)
NAME=JFcf_v4cf_yolojoint_btxrd_r0.02
TAG=btcf_fold0/V4-CF_yolojoint_btxrd_r0.02
JF=JF_v4cf_yolojoint_btxrd_r0.02
JF43=JF_s43_v4cf_yolojoint_btxrd_r0.02
TAG43=final_fold0_s43/V4-CF_yolojoint_btxrd_r0.02

{
stamp "BTXRD cross-fitting test fold 0: start"
cd $PILOT
for i in 0 1 2; do
  name=cfjx$i
  if [ ! -f runs/yolo/$name/done ]; then
    diskcheck
    while pgrep -f "code/train_yolo\.py" > /dev/null; do sleep 120; done
    if [ -d runs/yolo/$name ]; then mv runs/yolo/$name runs/yolo/${name}_incomplete_$(date +%s); fi
    stamp "train detector $name"
    $YPY code/train_yolo.py --name $name --data $DS/cfbt/data_cfjx$i.yaml --epochs 60 --patience 20 --device mps \
      > $LOG/train_$name.log 2>&1
    touch runs/yolo/$name/done
  fi
  if [ ! -f runs/pred/${name}_cls1.json ]; then
    stamp "predict $name"
    $YPY code/predict_yolo.py --weights runs/yolo/$name/weights/best.pt --out runs/pred/$name \
      --lists $DS/cf/inner${i}_heldout.txt $DS/cfbt/bt_inner${i}_heldout.txt \
      --dirs $DS/images/val datasets/btxrd_pilot/images/val --device cpu > $LOG/predict_$name.log 2>&1
  fi
done
if [ ! -f $BTP_TRAIN ]; then
  stamp "proposal files"
  python3 -I code/build_btcf_proposals.py 0 cfjx > $LOG/props_btcf_f0.log 2>&1
fi

if ! trained $TAG 0 42; then
  while pgrep -f "scripts\.(train_arm|train_joint)" > /dev/null; do sleep 60; done
  diskcheck; stamp "train $NAME"
  v4 -m scripts.train_joint --arm V4-CF --fold 0 --seed 42 --tag $TAG --device cpu --threads 6 \
    --proposals-file $P --btxrd-vqa $BTQ --btxrd-proposals $BTP_TRAIN --btxrd-train-key train > $LOG/train_btcf_f0.log 2>&1
fi
trained $TAG 0 42 || { stamp "$NAME did not complete"; exit 4; }

for role in test calibration; do
  if [ ! -f $VGDIR/runs/yolo_ablation/fold_0/${NAME}_$role.json ]; then
    stamp "eval $NAME FracAtlas $role"
    v4 -m scripts.eval_arm --name $NAME --tag $TAG --fold 0 --role $role --proposals-file $P > $LOG/eval_${NAME}_$role.log 2>&1
  fi
done
for name tag in $NAME $TAG $JF43 $TAG43; do
  for role in model_val test external; do
    if [ ! -f $VGDIR/runs/joint/fold_0/${name}_btxrd_$role.json ]; then
      stamp "eval $name BTXRD $role"
      v4 -m scripts.eval_joint --name $name --tag $tag --fold 0 --role $role --proposals-file $SW/r0.02/fold_0/proposals_fold0.json \
        --btxrd-vqa $BTQ --btxrd-proposals $BTP_INF > $LOG/evaljoint_${name}_$role.log 2>&1
    fi
  done
done
stamp "comparisons"
v4 -m scripts.compare_arms --fold 0 --role test --out compare_test_btcf $JF $NAME $JF43 > $LOG/compare_test_btcf.log 2>&1 \
  || stamp "FracAtlas comparison failed"
v4 -m scripts.btcf_report > $LOG/btcf_report.log 2>&1 || stamp "report failed"
stamp "BTXRD cross-fitting test fold 0: done"
} >> $QLOG
