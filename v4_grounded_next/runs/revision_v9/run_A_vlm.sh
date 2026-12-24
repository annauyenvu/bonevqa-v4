R=/Users/uyen/Downloads/BONEVQA/v4_grounded_next; cd $R; export HF_HOME=$(cd .hf_vlm 2>/dev/null && pwd || echo /Users/uyen/Downloads/BONEVQA/.hf_vlm) HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
for t in qwen25vl3b llavamed; do .venv_vlm/bin/python runs/revision_v9/zs_calval.py $t > runs/revision_v9/zs_$t.log 2>&1; tail -1 runs/revision_v9/zs_$t.log; done
