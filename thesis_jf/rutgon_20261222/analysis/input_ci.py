"""Độ nhạy của BoneVQA với biến đổi ảnh đầu vào. Trung bình năm fold; KTC ghép cặp theo nhóm ảnh liên quan (2.000 lần)."""
import json, sys, re
from pathlib import Path
import numpy as np
H = Path(__file__).parent; src = (H / 'per_fold_ci.py').read_text().split("SRC=")[0]; exec(src)
C = ['none', 'jpeg30', 'noise10', 'blur2', 'down512', 'crop80', 'hflip', 'rot90', 'invert']; F = [f for f in range(5) if all((H / f'input/pred_f{f}_{c}.json').exists() for c in C)] if len(sys.argv) < 2 else [int(x) for x in sys.argv[1]]
if len(sys.argv) > 2: C = sys.argv[2].split(',')
rng = np.random.default_rng(20261222); R = {c: dict(ap=[], sens=[], spec=[], m1=[], m0=[], d=[], b=[]) for c in C}; par = []
for f in F:
    P = {c: {r['image_id']: r for r in rd(H / f'input/pred_f{f}_{c}.json')} for c in C}; ref = lad(f, 'JF_v4cf_yolojoint_btxrd_r0.02'); ids = sorted(P['none']); assert set(ids) == set(ref) and all(set(P[c]) == set(ids) for c in C)
    par.append(max(abs(P['none'][i]['p_final'] - ref[i]) for i in ids)); y = np.array([P['none'][i]['y'] for i in ids]); g = np.array([comp[i] for i in ids]); grp = [np.where(g == u)[0] for u in np.unique(g)]
    boots = [np.concatenate([grp[j] for j in rng.integers(0, len(grp), len(grp))]) for _ in range(2000)]; p0 = np.array([P['none'][i]['p_final'] for i in ids]); b0 = np.array([ap(y[b], p0[b]) for b in boots])
    for c in C:
        p = np.array([P[c][i]['p_final'] for i in ids]); m = np.array([P[c][i]['m'] for i in ids]).astype(bool); r = R[c]; r['ap'].append(ap(y, p)); r['sens'].append((p[y == 1] >= .5).mean()); r['spec'].append((p[y == 0] < .5).mean()); r['m1'].append(m[y == 1].mean()); r['m0'].append(m[y == 0].mean()); r['d'].append(r['ap'][-1] - ap(y, p0)); r['b'].append(np.array([ap(y[b], p[b]) for b in boots]) - b0)
print('fold', F, 'lech toi da so voi danh gia goc', par); out = {}
for c, r in R.items():
    ci = np.percentile(np.mean(r['b'], 0), [2.5, 97.5]); out[c] = dict(**{k: float(np.mean(r[k])) for k in ('ap', 'sens', 'spec', 'm1', 'm0', 'd')}, ci=ci.tolist(), fold_ap=[float(x) for x in r['ap']])
    print(f"{c:8s} AP {out[c]['ap']:.3f} d {out[c]['d']:+.3f} [{ci[0]:+.3f};{ci[1]:+.3f}] sens {out[c]['sens']:.3f} spec {out[c]['spec']:.3f} m1 {out[c]['m1']:.3f} m0 {out[c]['m0']:.3f}", np.round(r['ap'], 3))
(H / ('input_ci.json' if len(F) == 5 and len(C) == 9 else 'input_ci_tam.json')).write_text(json.dumps(dict(folds=F, parity=par, res=out), indent=1)); print('da luu')
