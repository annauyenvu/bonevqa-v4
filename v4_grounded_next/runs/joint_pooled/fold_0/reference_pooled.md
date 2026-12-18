# Thông tin tham chiếu có giúp không? (fold 0)

Chênh lệch so với đầu ra gốc của chính mô hình đó (chỉ ảnh, câu hỏi gốc), khoảng tin cậy 95% trong ngoặc vuông.

## J_v4cf_yolojoint_btxrd

### Chẩn đoán loại u — BTXRD test (n = 791)

| Cách | Độ chính xác | Chính xác cân bằng | Lành/ác đúng | Số lớp đoán | Chênh độ chính xác |
|---|---|---|---|---|---|
| image only (plain question) | 0,377 | 0,182 | 0,717 | 5 | — |
| wording: age, sex in the question | 0,351 | 0,167 | 0,689 | 4 | −0,025 [−0,043; −0,007] |
| wording: age, sex, site in the question | 0,345 | 0,155 | 0,698 | 3 | −0,032 [−0,055; −0,008] |
| image + data prior (age + sex) | 0,389 | 0,190 | 0,737 | 6 | +0,013 [−0,008; +0,032] |
| metadata only (age + sex) | 0,310 | 0,111 | 0,807 | 1 | −0,067 [−0,108; −0,029] |
| image + data prior (site) | 0,463 | 0,285 | 0,732 | 6 | +0,086 [+0,052; +0,123] |
| metadata only (site) | 0,426 | 0,283 | 0,712 | 4 | +0,049 [−0,006; +0,101] |
| image + data prior (age + sex + site + region + view) | 0,466 | 0,279 | 0,748 | 7 | +0,090 [+0,057; +0,126] |
| metadata only (age + sex + site + region + view) | 0,436 | 0,294 | 0,737 | 7 | +0,059 [+0,005; +0,112] |
| image + KG prior (age, site edges) | 0,369 | 0,189 | 0,709 | 6 | −0,008 [−0,027; +0,012] |
| KG prior only (age, site edges) | 0,214 | 0,216 | 0,775 | 7 | −0,163 [−0,248; −0,081] |
| majority class (no image, no metadata) | 0,310 | 0,111 | 0,807 | 1 | −0,067 [−0,110; −0,025] |

### Chẩn đoán loại u — BTXRD external (n = 522)

| Cách | Độ chính xác | Chính xác cân bằng | Lành/ác đúng | Số lớp đoán | Chênh độ chính xác |
|---|---|---|---|---|---|
| image only (plain question) | 0,287 | 0,161 | 0,665 | 5 | — |
| wording: age, sex in the question | 0,270 | 0,152 | 0,636 | 4 | −0,017 [−0,039; +0,004] |
| wording: age, sex, site in the question | 0,268 | 0,146 | 0,657 | 3 | −0,019 [−0,048; +0,010] |
| image + data prior (age + sex) | 0,305 | 0,174 | 0,699 | 6 | +0,017 [−0,006; +0,041] |
| metadata only (age + sex) | 0,239 | 0,111 | 0,795 | 1 | −0,048 [−0,100; +0,006] |
| image + data prior (site) | 0,375 | 0,217 | 0,686 | 5 | +0,088 [+0,051; +0,125] |
| metadata only (site) | 0,345 | 0,237 | 0,682 | 4 | +0,057 [−0,002; +0,118] |
| image + data prior (age + sex + site + region + view) | 0,387 | 0,223 | 0,709 | 5 | +0,100 [+0,062; +0,142] |
| metadata only (age + sex + site + region + view) | 0,356 | 0,231 | 0,720 | 7 | +0,069 [+0,004; +0,125] |
| image + KG prior (age, site edges) | 0,287 | 0,162 | 0,667 | 5 | +0,000 [−0,025; +0,023] |
| KG prior only (age, site edges) | 0,230 | 0,240 | 0,793 | 7 | −0,057 [−0,149; +0,041] |
| majority class (no image, no metadata) | 0,239 | 0,111 | 0,795 | 1 | −0,048 [−0,103; +0,002] |

### Lành hay ác — BTXRD test (n = 791, dương 153)

| Cách | AUPRC | AUROC | Chênh AUROC |
|---|---|---|---|
| image only (plain question) | 0,426 | 0,678 | — |
| wording: age, sex in the question | 0,418 | 0,673 | −0,005 [−0,015; +0,005] |
| wording: age, sex, site in the question | 0,158 | 0,421 | −0,257 [−0,351; −0,163] |
| image + data prior (age + sex) | 0,426 | 0,678 | +0,000 [+0,000; +0,000] |
| metadata only (age + sex) | 0,218 | 0,540 | −0,138 [−0,239; −0,032] |
| image + data prior (site) | 0,444 | 0,708 | +0,029 [+0,018; +0,042] |
| metadata only (site) | 0,267 | 0,665 | −0,013 [−0,084; +0,063] |
| image + data prior (age + sex + site + region + view) | 0,434 | 0,696 | +0,018 [+0,010; +0,026] |
| metadata only (age + sex + site + region + view) | 0,306 | 0,682 | +0,004 [−0,076; +0,086] |
| proposal flag only | 0,190 | 0,488 | −0,190 [−0,240; −0,137] |

### Lành hay ác — BTXRD external (n = 522, dương 107)

| Cách | AUPRC | AUROC | Chênh AUROC |
|---|---|---|---|
| image only (plain question) | 0,385 | 0,610 | — |
| wording: age, sex in the question | 0,380 | 0,607 | −0,003 [−0,015; +0,009] |
| wording: age, sex, site in the question | 0,173 | 0,427 | −0,182 [−0,297; −0,045] |
| image + data prior (age + sex) | 0,385 | 0,610 | +0,000 [+0,000; +0,000] |
| metadata only (age + sex) | 0,254 | 0,572 | −0,038 [−0,165; +0,096] |
| image + data prior (site) | 0,397 | 0,636 | +0,026 [+0,012; +0,042] |
| metadata only (site) | 0,254 | 0,620 | +0,010 [−0,088; +0,101] |
| image + data prior (age + sex + site + region + view) | 0,387 | 0,626 | +0,017 [+0,007; +0,027] |
| metadata only (age + sex + site + region + view) | 0,314 | 0,642 | +0,032 [−0,064; +0,134] |
| proposal flag only | 0,200 | 0,486 | −0,124 [−0,190; −0,051] |

### Có u không — BTXRD test (n = 1395, dương 791)

| Cách | AUPRC | AUROC | Chênh AUROC |
|---|---|---|---|
| image only (plain question) | 0,910 | 0,888 | — |
| wording: age, sex in the question | 0,909 | 0,886 | −0,002 [−0,005; +0,001] |
| image + data prior (age + sex) | 0,911 | 0,890 | +0,002 [−0,005; +0,008] |
| metadata only (age + sex) | 0,679 | 0,626 | −0,262 [−0,315; −0,210] |
| image + data prior (age + sex + region + view) | 0,913 | 0,891 | +0,003 [−0,002; +0,008] |
| metadata only (age + sex + region + view) | 0,710 | 0,671 | −0,217 [−0,263; −0,169] |
| proposal flag only | 0,771 | 0,794 | −0,095 [−0,111; −0,078] |

### Có u không — BTXRD external (n = 808, dương 522)

| Cách | AUPRC | AUROC | Chênh AUROC |
|---|---|---|---|
| image only (plain question) | 0,906 | 0,842 | — |
| wording: age, sex in the question | 0,905 | 0,837 | −0,005 [−0,009; −0,001] |
| image + data prior (age + sex) | 0,905 | 0,845 | +0,003 [−0,009; +0,015] |
| metadata only (age + sex) | 0,745 | 0,622 | −0,220 [−0,289; −0,153] |
| image + data prior (age + sex + region + view) | 0,906 | 0,846 | +0,004 [−0,005; +0,013] |
| metadata only (age + sex + region + view) | 0,762 | 0,666 | −0,176 [−0,243; −0,114] |
| proposal flag only | 0,800 | 0,763 | −0,079 [−0,103; −0,056] |

### Gãy xương — FracAtlas test (n = 803, gãy 143)

| Cách | AUPRC | AUROC | Chênh AUPRC |
|---|---|---|---|
| image only | 0,799 | 0,931 | — |
| image + data prior (region + view) | 0,799 | 0,931 | +0,000 [+0,000; +0,000] |
| metadata only (region + view) | 0,312 | 0,703 | −0,487 [−0,556; −0,409] |
| image + data prior (region + view + hardware) | 0,799 | 0,931 | +0,000 [+0,000; +0,000] |
| metadata only (region + view + hardware) | 0,421 | 0,742 | −0,378 [−0,449; −0,308] |
| image + data prior (hardware) | 0,799 | 0,931 | +0,001 [−0,000; +0,003] |
| metadata only (hardware) | 0,259 | 0,549 | −0,540 [−0,599; −0,482] |
