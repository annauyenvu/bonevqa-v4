# Amendment 1 to PROTOCOL.md

Written 2026-12-23 11:10 +0700, before any FracAtlas test result of the retrained controls was read. (The training logs, including model-val
metrics of the flag runs on folds 0 and 1, had been seen while checking progress.)

Training was stopped by the authors after 3 of 15 runs: JF-flag, folds 0, 1, 2, seed 42. PROTOCOL.md allows an arm to be reported only when five
folds are complete. This amendment deviates from that rule and fixes, before looking:
1. The three completed folds are analysed once and reported in the Supplementary Material as an interim, incomplete result, whatever their direction.
2. Contrasts: C1 = JF - JF-flag and C3 = JF-flag - Base, mean of the three per-fold AUPRC values; paired component bootstrap within folds, 2,000
   resamples; 95% interval; 90% interval against the unchanged margin of 0.02. C2 and C4 cannot be computed.
3. The five-fold statement of PROTOCOL.md is not replaced. If folds 3 and 4 are trained later, the five-fold result is reported in place of this one,
   whatever the interim result shows.
4. Validity checks before use: the flag mode was active in training and inference, same proposals file and number of updates as JF.
