# B34 validation

config: `configs/capture_fixedwing_b37_delay.yaml`  
variant: `b33_best`  
suite: `stability`  
seeds: `[429101, 429102, 429103, 429104, 429105, 429106, 429107, 429108, 429109, 429110, 429111, 429112, 429113, 429114, 429115, 429116, 429117, 429118, 429119, 429120]`

| condition | captured | rate | 95% CI | median s | failures |
|---|---:|---:|---|---:|---|
| nominal | 296/300 | 98.7% | 96.6–99.5% | 8.54 | {'position': 3, 'bounds': 1} |
| delay1 | 247/300 | 82.3% | 77.6–86.2% | 8.50 | {'position': 45, 'bounds': 8} |
| delay2 | 120/300 | 40.0% | 34.6–45.6% | 8.31 | {'position': 124, 'bounds': 53, 'timeout': 3} |
| gust | 272/300 | 90.7% | 86.8–93.5% | 8.60 | {'position': 22, 'bounds': 5, 'speed': 1} |
| noise1 | 254/300 | 84.7% | 80.2–88.3% | 8.50 | {'position': 40, 'bounds': 6} |
| gimbal_low | 296/300 | 98.7% | 96.6–99.5% | 8.54 | {'position': 3, 'bounds': 1} |
| init120 | 231/300 | 77.0% | 71.9–81.4% | 7.86 | {'position': 53, 'bounds': 16} |
| target110 | 269/300 | 89.7% | 85.7–92.6% | 16.46 | {'bounds': 6, 'timeout': 13, 'speed': 5, 'position': 7} |

**Combined:** 1985/2400 = 82.7% (95% CI 81.1–84.2%)
