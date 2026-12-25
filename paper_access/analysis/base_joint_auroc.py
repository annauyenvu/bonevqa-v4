"""Mean per-fold AUROC of the models of base_joint.py (AUROC column of the Base-Joint table in Supplementary Section S14).
Base-Joint and the fusions are rebuilt by the first lines of base_joint.py, which stays as it was when its protocol was written.
OMP_NUM_THREADS=4 python -I base_joint_auroc.py"""
import sys; from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.argv = sys.argv[:1]
src = (HERE / "base_joint.py").read_text(); exec(compile(src[:src.index("\nBB = boots(")], str(HERE / "base_joint.py"), "exec"))
A = {k: [auroc(y[fo == f], p[fo == f]) for f in range(5)] for k, p in P.items()}
(HERE.parent / "results/base_joint_auroc_folds.json").write_text(json.dumps(A, indent=1))
for k, v in A.items(): print(k, round(float(np.mean(v)), 3))
