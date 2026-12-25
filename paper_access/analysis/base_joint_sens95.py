"""Sensitivity at 95% specificity of Base-Joint (column Sens.@95 of Table IX); per-fold thresholds on the normal test images, as in strata_reliability.py.
The models are rebuilt by the first lines of base_joint.py, which stays as it was when its protocol was written.
OMP_NUM_THREADS=4 python -I base_joint_sens95.py"""
import sys; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.argv = sys.argv[:1]
src = (HERE / "base_joint.py").read_text(); exec(compile(src[:src.index("\nBB = boots(")], str(HERE / "base_joint.py"), "exec"))
def sens_at(p, sp):
    out = []
    for f in range(5):
        i = np.where(fo == f)[0]; t = np.quantile(p[i][y[i] == 0], sp, method="higher"); out.append(float((p[i][y[i] == 1] > t).mean()))
    return out
A = {k: sens_at(p, .95) for k, p in P.items()}
(HERE.parent / "results/base_joint_sens95.json").write_text(json.dumps(A, indent=1))
for k, v in A.items(): print(k, round(float(np.mean(v)), 3))
