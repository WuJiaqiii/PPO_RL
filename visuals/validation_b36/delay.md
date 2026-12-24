# B34 validation

config: `configs/capture_fixedwing_b36_delay.yaml`  
variant: `b33_best`  
suite: `delay`  
seeds: `[429101, 429102, 429103, 429104, 429105, 429106, 429107, 429108, 429109, 429110, 429111, 429112, 429113, 429114, 429115, 429116, 429117, 429118, 429119, 429120]`

| condition | captured | rate | 95% CI | median s | failures |
|---|---:|---:|---|---:|---|
| delay1 | 191/300 | 63.7% | 58.1–68.9% | 8.52 | {'position': 85, 'bounds': 22, 'speed': 1, 'timeout': 1} |
| delay2 | 97/300 | 32.3% | 27.3–37.8% | 8.34 | {'bounds': 53, 'position': 147, 'timeout': 3} |

**Combined:** 288/600 = 48.0% (95% CI 44.0–52.0%)
