# Thử cross-fitting BTXRD trên fold 0

## Proposal lúc huấn luyện (tỉ lệ ảnh có ít nhất một hộp)

| Tập | Ảnh dương tính có hộp | Ảnh âm tính có hộp |
|---|---:|---:|
| BTXRD train, in-sample (JF) | 0.813 | 0.006 |
| BTXRD train, cross-fit (JFcf) | 0.448 | 0.023 |
| BTXRD val (detector outer) | 0.493 | 0.019 |
| BTXRD test TT1 (detector outer) | 0.595 | 0.019 |
| FracAtlas train, cross-fit cũ (JF) | 0.504 | 0.022 |
| FracAtlas train, cross-fit mới (JFcf) | 0.504 | 0.018 |

## FracAtlas test fold 0 (803 ảnh)

| Mô hình | AUPRC | AUROC |
|---|---:|---:|
| JF (BTXRD train in-sample, seed 42) | 0.863 | 0.941 |
| JFcf (BTXRD train cross-fit, seed 42) | 0.862 | 0.942 |
| JF seed 43 | 0.862 | 0.940 |

| Chênh so với JF | AUPRC [KTC 95%] | AUROC [KTC 95%] |
|---|---:|---:|
| JFcf (BTXRD train cross-fit, seed 42) | -0.001 [-0.014; +0.011] | +0.002 [-0.003; +0.007] |
| JF seed 43 | -0.001 [-0.011; +0.008] | -0.000 [-0.005; +0.004] |

## BTXRD test gộp (1.395 ảnh)

| Endpoint | Độ đo | JF | JFcf | JF seed 43 | JFcf − JF [KTC 95%] | seed 43 − JF [KTC 95%] |
|---|---|---:|---:|---:|---:|---:|
| tumor | auroc | 0.864 | 0.873 | 0.862 | +0.009 [-0.001; +0.019] | -0.002 [-0.010; +0.006] |
| tumor | auprc | 0.882 | 0.905 | 0.893 | +0.023 [+0.008; +0.040] | +0.011 [-0.003; +0.025] |
| malignancy | auroc | 0.697 | 0.692 | 0.692 | -0.004 [-0.047; +0.038] | -0.004 [-0.028; +0.020] |
| malignancy | auprc | 0.491 | 0.446 | 0.463 | -0.045 [-0.103; +0.016] | -0.027 [-0.077; +0.023] |
| diagnosis | accuracy | 0.375 | 0.374 | 0.377 | -0.001 [-0.024; +0.021] | +0.001 [-0.014; +0.016] |
| diagnosis | balanced_accuracy | 0.172 | 0.178 | 0.176 | +0.006 [-0.008; +0.021] | +0.004 [-0.004; +0.013] |

## BTXRD val

| Endpoint | Độ đo | JF | JFcf | JF seed 43 | JFcf − JF [KTC 95%] | seed 43 − JF [KTC 95%] |
|---|---|---:|---:|---:|---:|---:|
| tumor | auroc | 0.847 | 0.853 | 0.852 | +0.006 [-0.014; +0.026] | +0.005 [-0.011; +0.020] |
| tumor | auprc | 0.826 | 0.836 | 0.826 | +0.010 [-0.027; +0.047] | +0.000 [-0.029; +0.028] |
| malignancy | auroc | 0.850 | 0.900 | 0.844 | +0.050 [-0.020; +0.165] | -0.005 [-0.044; +0.035] |
| malignancy | auprc | 0.683 | 0.690 | 0.518 | +0.007 [-0.153; +0.197] | -0.165 [-0.372; +0.074] |
| diagnosis | accuracy | 0.530 | 0.522 | 0.537 | -0.007 [-0.067; +0.059] | +0.007 [-0.031; +0.048] |
| diagnosis | balanced_accuracy | 0.218 | 0.223 | 0.235 | +0.006 [-0.039; +0.057] | +0.017 [-0.004; +0.058] |

## BTXRD test gộp theo trung tâm (AUROC có u / AUROC ác tính / độ chính xác chẩn đoán)

| Mô hình | Trung tâm 1 | Trung tâm 2–3 |
|---|---|---|
| JF (BTXRD train in-sample, seed 42) | 0.907 / 0.881 / 0.546 | 0.813 / 0.614 / 0.287 |
| JFcf (BTXRD train cross-fit, seed 42) | 0.916 / 0.868 / 0.513 | 0.819 / 0.611 / 0.303 |
| JF seed 43 | 0.911 / 0.869 / 0.532 | 0.810 / 0.614 / 0.297 |
