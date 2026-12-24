source /Users/uyen/Downloads/BONEVQA/v4_grounded_next/env.sh; export OMP_NUM_THREADS=3
D=$VG/runs/revision_v9; for f in 0 1 2; do $PY $D/threshold_content.py $f > $D/B_$f.log 2>&1 & done; wait; for f in 3 4; do $PY $D/threshold_content.py $f > $D/B_$f.log 2>&1 & done; wait; grep -h done $D/B_*.log
