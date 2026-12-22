"""KTC ghép cặp theo component cho AUPRC gãy xương: BoneVQA − baseline, BoneVQA − cấu hình gợi ý vùng FRCNN, và gợi ý vùng − baseline.
Bản tái dùng của output/ieee_access_jf_20261122/analysis/compare_methods.py (cùng dữ liệu, cùng seed bootstrap)."""
import json
from pathlib import Path
import numpy as np
ROOT=Path('/Users/uyen/Downloads/BONEVQA');S=ROOT/'refactor_v2/reports/local_noaux_refinement_v1';Y=ROOT/'v4_grounded_next/runs/yolo_ablation';A43=ROOT/'refactor_v2/reports/v5_studies/access_v1'
CAN='Is there a fracture in this X-ray?';rd=lambda p:json.load(open(p))
comp={im:k for k,c in enumerate(rd(ROOT/'.evaluation_runtime/data/fracatlas_component_cv_v3/manifest.json')['components']) for im in c}
can=lambda p:{r['image_id']:float(r['p_yes']) for r in rd(p)['records'] if r['question']==CAN}
lad=lambda f,n:{r['image_id']:float(r['p_final']) for r in rd(Y/f'fold_{f}/{n}_test.json')['rows']}
def ap(y,p):
    o=np.argsort(-p,kind='mergesort');y=y[o];p=p[o];tp=np.cumsum(y);fp=np.cumsum(1-y);last=np.r_[np.where(np.diff(p))[0],len(p)-1];tp,fp=tp[last],fp[last]
    return float(np.sum(np.diff(np.r_[0.,tp/y.sum()])*tp/(tp+fp)))
SRC={'base':lambda f:can(S/f'fold_{f}/B/test_predictions.json'),'rp_frcnn':lambda f:can(S/f'fold_{f}/local_real_noaux/test_predictions.json'),
 'cf_frcnn':lambda f:lad(f,'B_v4cf_frcnn'),'yolo':lambda f:lad(f,'D2_v4cf_yolojoint'),'joint':lambda f:lad(f,'J_v4cf_yolojoint_btxrd'),'bonevqa':lambda f:lad(f,'JF_v4cf_yolojoint_btxrd_r0.02'),'bonevqa_s43':lambda f:lad(f,'JF_s43_v4cf_yolojoint_btxrd_r0.02'),
 'base_s43':lambda f:can(A43/f'fold_{f}/B_seed43/test_predictions.json'),'rp_frcnn_s43':lambda f:can(A43/f'fold_{f}/V4_seed43/test_predictions.json')}
PAIRS=[('bonevqa','base'),('bonevqa','rp_frcnn'),('rp_frcnn','base'),('rp_frcnn_s43','base_s43'),('cf_frcnn','rp_frcnn'),('yolo','cf_frcnn'),('joint','yolo'),('bonevqa','joint'),('bonevqa_s43','base'),('bonevqa_s43','bonevqa')]
out={'fold':{},'mean':{},'ap':{}};rng=np.random.default_rng(20261122);BD={p:[] for p in PAIRS};PT={p:[] for p in PAIRS};APS={k:[] for k in SRC}
for f in range(5):
    lab={r['image_id']:int(r['y']) for r in rd(Y/f'fold_{f}/A_v4_sealed_frcnn_test.json')['rows']};ids=sorted(lab);y=np.array([lab[i] for i in ids]);c=np.array([comp[i] for i in ids])
    P={k:np.array([g(f)[i] for i in ids]) for k,g in ((k,(lambda ff,s=s:_c(s,ff))) for k,s in SRC.items())} if False else {}
    for k,g in SRC.items():
        d=g(f);P[k]=np.array([d[i] for i in ids]);APS[k].append(ap(y,P[k]))
    grp=[np.where(c==u)[0] for u in np.unique(c)];boots=[np.concatenate([grp[j] for j in rng.integers(0,len(grp),len(grp))]) for _ in range(2000)]
    BA={k:np.array([ap(y[b],p[b]) for b in boots]) for k,p in P.items()}
    for a,b in PAIRS:
        d=BA[a]-BA[b];pt=APS[a][-1]-APS[b][-1];BD[a,b].append(d);PT[a,b].append(pt);out['fold'].setdefault(f'{a}-{b}',[]).append([pt,*map(float,np.percentile(d,[2.5,97.5]))])
for a,b in PAIRS:
    d=np.mean(BD[a,b],0);out['mean'][f'{a}-{b}']=[float(np.mean(PT[a,b])),*map(float,np.percentile(d,[2.5,97.5]))]
out['ap']={k:v+[float(np.mean(v))] for k,v in APS.items()}
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=1))
for k,v in out['ap'].items():print(k,' '.join(f'{x:.3f}' for x in v))
for k,v in out['fold'].items():print(k,' | '.join(f'{x[0]:+.3f} [{x[1]:+.3f};{x[2]:+.3f}]' for x in v),'| MEAN',' '.join(f'{x:+.3f}' for x in out['mean'][k]))
