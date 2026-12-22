#!/bin/zsh
# Ba tiến trình độc lập: detector fold 1-4; VQA fold 0,2,4; VQA fold 1,3 (chờ hộp của detector).
H=/Users/uyen/Downloads/BONEVQA/output/luan_van_rutgon_20261222/sources/analysis
(cd /Users/uyen/Downloads/BONEVQA/yolo_pilot && for f in 1 2 3 4; do venv/bin/python -B $H/input_yolo.py $f; done) > $H/input/yolo.log 2>&1 &
(source /Users/uyen/Downloads/BONEVQA/v4_grounded_next/env.sh; cd $VG; $PY $H/input_vqa.py 0 2 4) > $H/input/vqa_a.log 2>&1 &
(source /Users/uyen/Downloads/BONEVQA/v4_grounded_next/env.sh; cd $VG; $PY $H/input_vqa.py 1 3) > $H/input/vqa_b.log 2>&1 &
wait; echo DONE; ls $H/input/pred_* | wc -l
