# B34 validation

config: `configs/capture_fixedwing_b38_ppn.yaml`  
variant: `b33_best`  
suite: `maneuver`  
seeds: `[429101, 429102, 429103, 429104, 429105, 429106, 429107, 429108, 429109, 429110, 429111, 429112, 429113, 429114, 429115, 429116, 429117, 429118, 429119, 429120]`

| condition | captured | rate | 95% CI | median s | failures |
|---|---:|---:|---|---:|---|
| routine | 180/180 | 100.0% | 97.9–100.0% | 8.38 | {} |
| complex | 77/120 | 64.2% | 55.3–72.2% | 8.70 | {'position': 43} |

**Combined:** 257/300 = 85.7% (95% CI 81.2–89.2%)
