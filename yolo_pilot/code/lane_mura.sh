#!/bin/zsh
# Second external check on MURA v1.1 valid (protocol v2, v4_grounded_next/runs/external_mura/PROTOCOL.md, locked
# 07/12/2026 before any prediction).
# Waits for JF seed 43 to finish, then runs inference only, one job at a time: YOLOv8, JF, Base, V4; then metrics.
# Restartable: every step skips an existing output.
set -e
LANE=mura
source /Users/uyen/Downloads/BONEVQA/yolo_pilot/code/folds_lib.sh
A=/Users/uyen/Downloads/BONEVQA/paper_jf/analysis
{
stamp "MURA: waiting for JF seed 43"
until grep -q "JF seed 43: all folds done" $PILOT/logs/seed43.log; do
  grep -qE "did not complete|missing|STOP" $PILOT/logs/seed43.log && { stamp "seed 43 lane failed; MURA not started"; exit 5; }
  sleep 300
done
while pgrep -f "scripts\.(train_arm|train_joint)" > /dev/null; do sleep 60; done
for f in 0 1 2 3 4; do stamp "yolo fold $f"; (cd $A; $YPY -I mura_ext.py yolo $f) > $LOG/mura_yolo_f$f.log 2>&1; done
for f in 0 1 2 3 4; do stamp "jf fold $f"; v4 $A/mura_ext.py jf $f > $LOG/mura_jf_f$f.log 2>&1; done
for arm in B V4; do for f in 0 1 2 3 4; do stamp "$arm fold $f"; v4 $A/mura_ext.py refv2 $f $arm > $LOG/mura_${arm}_f$f.log 2>&1; done; done
stamp "analyze"; (cd $A; $YPY -I mura_analyze.py) > $LOG/mura_analyze.log 2>&1
stamp "MURA: all done"
} >> $PILOT/logs/mura.log 2>&1
