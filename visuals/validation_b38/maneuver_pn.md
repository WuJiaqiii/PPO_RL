# B34 validation

config: `configs/capture_fixedwing_b37.yaml`  
variant: `b33_best`  
suite: `maneuver`  
seeds: `[429101, 429102, 429103, 429104, 429105, 429106, 429107, 429108, 429109, 429110, 429111, 429112, 429113, 429114, 429115, 429116, 429117, 429118, 429119, 429120]`

| condition | captured | rate | 95% CI | median s | failures |
|---|---:|---:|---|---:|---|
| routine | 179/180 | 99.4% | 96.9–99.9% | 8.50 | {'position': 1} |
| complex | 114/120 | 95.0% | 89.5–97.7% | 8.70 | {'position': 5, 'bounds': 1} |

**Combined:** 293/300 = 97.7% (95% CI 95.3–98.9%)
