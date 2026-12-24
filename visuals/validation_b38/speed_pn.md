# B34 validation

config: `configs/capture_fixedwing_b37.yaml`  
variant: `b33_best`  
suite: `speed`  
seeds: `[429101, 429102, 429103, 429104, 429105]`

| condition | captured | rate | 95% CI | median s | failures |
|---|---:|---:|---|---:|---|
| nominal | 74/75 | 98.7% | 92.8–99.8% | 8.50 | {'position': 1} |
| init80 | 74/75 | 98.7% | 92.8–99.8% | 11.27 | {'position': 1} |
| init120 | 60/75 | 80.0% | 69.6–87.5% | 7.69 | {'position': 10, 'bounds': 5} |
| init125 | 47/75 | 62.7% | 51.4–72.7% | 8.90 | {'position': 22, 'bounds': 3, 'speed': 3} |

**Combined:** 255/300 = 85.0% (95% CI 80.5–88.6%)
