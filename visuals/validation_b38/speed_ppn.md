# B34 validation

config: `configs/capture_fixedwing_b38_ppn.yaml`  
variant: `b33_best`  
suite: `speed`  
seeds: `[429101, 429102, 429103, 429104, 429105]`

| condition | captured | rate | 95% CI | median s | failures |
|---|---:|---:|---|---:|---|
| nominal | 67/75 | 89.3% | 80.3–94.5% | 8.36 | {'position': 8} |
| init80 | 63/75 | 84.0% | 74.1–90.6% | 10.92 | {'speed': 1, 'position': 11} |
| init120 | 68/75 | 90.7% | 82.0–95.4% | 7.37 | {'position': 7} |
| init125 | 53/75 | 70.7% | 59.6–79.8% | 7.52 | {'position': 22} |

**Combined:** 251/300 = 83.7% (95% CI 79.1–87.4%)
