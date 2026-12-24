source /Users/uyen/Downloads/BONEVQA/v4_grounded_next/env.sh; export OMP_NUM_THREADS=2; D=$VG/runs/revision_v9
go(){ $PY $D/mobilenet_calval.py $1 > $D/mb_$1.log 2>&1; tail -1 $D/mb_$1.log; }
go 0 & go 1 &
until [ "$(find $D/preds -name 'r284_fold*.json' | wc -l)" -eq 5 ] || ! pgrep -f threshold_content.py >/dev/null; do sleep 15; done
go 2 & go 3 & go 4 & wait
