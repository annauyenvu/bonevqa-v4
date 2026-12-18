# Thông tin tham chiếu có giúp không? (fold 0)

Chênh lệch so với đầu ra gốc của chính mô hình đó (chỉ ảnh, câu hỏi gốc), khoảng tin cậy 95% trong ngoặc vuông.

## JF_v4cf_yolojoint_btxrd_r0.02

### Chẩn đoán loại u — BTXRD test (n = 791)

| Cách | Độ chính xác | Chính xác cân bằng | Lành/ác đúng | Số lớp đoán | Chênh độ chính xác |
|---|---|---|---|---|---|
| image only (plain question) | 0,381 | 0,176 | 0,774 | 5 | — |
| wording: age, sex in the question | 0,369 | 0,169 | 0,775 | 5 | −0,011 [−0,028; +0,004] |
| wording: age, sex, site in the question | 0,358 | 0,155 | 0,786 | 3 | −0,023 [−0,041; −0,005] |
| image + data prior (age + sex) | 0,382 | 0,180 | 0,785 | 5 | +0,001 [−0,021; +0,026] |
| metadata only (age + sex) | 0,310 | 0,111 | 0,807 | 1 | −0,071 [−0,104; −0,037] |
| image + data prior (site) | 0,451 | 0,251 | 0,762 | 6 | +0,071 [+0,040; +0,104] |
| metadata only (site) | 0,426 | 0,283 | 0,712 | 4 | +0,046 [−0,007; +0,094] |
| image + data prior (age + sex + site + region + view) | 0,463 | 0,254 | 0,774 | 7 | +0,082 [+0,050; +0,116] |
| metadata only (age + sex + site + region + view) | 0,436 | 0,294 | 0,737 | 7 | +0,056 [+0,001; +0,107] |
| image + KG prior (age, site edges) | 0,381 | 0,182 | 0,766 | 6 | +0,000 [−0,019; +0,019] |
| KG prior only (age, site edges) | 0,214 | 0,216 | 0,775 | 7 | −0,167 [−0,249; −0,087] |
| majority class (no image, no metadata) | 0,310 | 0,111 | 0,807 | 1 | −0,071 [−0,106; −0,037] |

### Chẩn đoán loại u — BTXRD external (n = 522)

| Cách | Độ chính xác | Chính xác cân bằng | Lành/ác đúng | Số lớp đoán | Chênh độ chính xác |
|---|---|---|---|---|---|
| image only (plain question) | 0,297 | 0,160 | 0,738 | 5 | — |
| wording: age, sex in the question | 0,293 | 0,158 | 0,741 | 4 | −0,004 [−0,017; +0,011] |
| wording: age, sex, site in the question | 0,274 | 0,142 | 0,753 | 2 | −0,023 [−0,046; +0,000] |
| image + data prior (age + sex) | 0,308 | 0,169 | 0,764 | 5 | +0,011 [−0,013; +0,037] |
| metadata only (age + sex) | 0,239 | 0,111 | 0,795 | 1 | −0,057 [−0,100; −0,016] |
| image + data prior (site) | 0,366 | 0,206 | 0,726 | 5 | +0,069 [+0,037; +0,104] |
| metadata only (site) | 0,345 | 0,237 | 0,682 | 4 | +0,048 [−0,008; +0,105] |
| image + data prior (age + sex + site + region + view) | 0,385 | 0,218 | 0,743 | 5 | +0,088 [+0,050; +0,129] |
| metadata only (age + sex + site + region + view) | 0,356 | 0,231 | 0,720 | 7 | +0,059 [−0,000; +0,116] |
| image + KG prior (age, site edges) | 0,299 | 0,164 | 0,738 | 6 | +0,002 [−0,021; +0,022] |
| KG prior only (age, site edges) | 0,230 | 0,240 | 0,793 | 7 | −0,067 [−0,158; +0,030] |
| majority class (no image, no metadata) | 0,239 | 0,111 | 0,795 | 1 | −0,057 [−0,102; −0,017] |

### Lành hay ác — BTXRD test (n = 791, dương 153)

| Cách | AUPRC | AUROC | Chênh AUROC |
|---|---|---|---|
| image only (plain question) | 0,491 | 0,697 | — |
| wording: age, sex in the question | 0,449 | 0,700 | +0,004 [−0,017; +0,025] |
| wording: age, sex, site in the question | 0,244 | 0,632 | −0,065 [−0,107; −0,021] |
| image + data prior (age + sex) | 0,491 | 0,697 | +0,000 [+0,000; +0,000] |
| metadata only (age + sex) | 0,218 | 0,540 | −0,156 [−0,264; −0,048] |
| image + data prior (site) | 0,501 | 0,713 | +0,016 [+0,010; +0,023] |
| metadata only (site) | 0,267 | 0,665 | −0,032 [−0,103; +0,044] |
| image + data prior (age + sex + site + region + view) | 0,491 | 0,697 | +0,000 [+0,000; +0,000] |
| metadata only (age + sex + site + region + view) | 0,306 | 0,682 | −0,014 [−0,099; +0,068] |
| proposal flag only | 0,188 | 0,480 | −0,216 [−0,255; −0,176] |

### Lành hay ác — BTXRD external (n = 522, dương 107)

| Cách | AUPRC | AUROC | Chênh AUROC |
|---|---|---|---|
| image only (plain question) | 0,435 | 0,614 | — |
| wording: age, sex in the question | 0,393 | 0,607 | −0,007 [−0,032; +0,019] |
| wording: age, sex, site in the question | 0,211 | 0,541 | −0,073 [−0,124; −0,021] |
| image + data prior (age + sex) | 0,435 | 0,614 | +0,000 [+0,000; +0,000] |
| metadata only (age + sex) | 0,254 | 0,572 | −0,042 [−0,175; +0,095] |
| image + data prior (site) | 0,438 | 0,627 | +0,013 [+0,006; +0,022] |
| metadata only (site) | 0,254 | 0,620 | +0,005 [−0,092; +0,098] |
| image + data prior (age + sex + site + region + view) | 0,435 | 0,614 | +0,000 [+0,000; +0,000] |
| metadata only (age + sex + site + region + view) | 0,314 | 0,642 | +0,027 [−0,075; +0,132] |
| proposal flag only | 0,193 | 0,458 | −0,156 [−0,209; −0,099] |

### Có u không — BTXRD test (n = 1395, dương 791)

| Cách | AUPRC | AUROC | Chênh AUROC |
|---|---|---|---|
| image only (plain question) | 0,882 | 0,864 | — |
| wording: age, sex in the question | 0,881 | 0,865 | +0,001 [−0,005; +0,007] |
| image + data prior (age + sex) | 0,897 | 0,870 | +0,007 [−0,002; +0,015] |
| metadata only (age + sex) | 0,679 | 0,626 | −0,238 [−0,290; −0,184] |
| image + data prior (age + sex + region + view) | 0,900 | 0,872 | +0,009 [+0,000; +0,017] |
| metadata only (age + sex + region + view) | 0,710 | 0,671 | −0,192 [−0,238; −0,143] |
| proposal flag only | 0,813 | 0,818 | −0,045 [−0,060; −0,031] |

### Có u không — BTXRD external (n = 808, dương 522)

| Cách | AUPRC | AUROC | Chênh AUROC |
|---|---|---|---|
| image only (plain question) | 0,885 | 0,813 | — |
| wording: age, sex in the question | 0,880 | 0,808 | −0,005 [−0,017; +0,007] |
| image + data prior (age + sex) | 0,898 | 0,825 | +0,013 [−0,001; +0,027] |
| metadata only (age + sex) | 0,745 | 0,622 | −0,190 [−0,261; −0,120] |
| image + data prior (age + sex + region + view) | 0,902 | 0,828 | +0,016 [+0,002; +0,030] |
| metadata only (age + sex + region + view) | 0,762 | 0,666 | −0,147 [−0,217; −0,082] |
| proposal flag only | 0,831 | 0,791 | −0,022 [−0,043; −0,000] |

### Gãy xương — FracAtlas test (n = 803, gãy 143)

| Cách | AUPRC | AUROC | Chênh AUPRC |
|---|---|---|---|
| image only | 0,863 | 0,941 | — |
| image + data prior (region + view) | 0,863 | 0,941 | +0,000 [+0,000; +0,000] |
| metadata only (region + view) | 0,312 | 0,703 | −0,551 [−0,620; −0,471] |
| image + data prior (region + view + hardware) | 0,863 | 0,941 | +0,000 [+0,000; +0,000] |
| metadata only (region + view + hardware) | 0,421 | 0,742 | −0,443 [−0,514; −0,368] |
| image + data prior (hardware) | 0,863 | 0,941 | +0,000 [−0,000; +0,001] |
| metadata only (hardware) | 0,259 | 0,549 | −0,605 [−0,663; −0,546] |
