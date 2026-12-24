# B34 validation

config: `configs/capture_fixedwing_b35.yaml`  
variant: `b33_best`  
suite: `stability`  
seeds: `[429101, 429102, 429103, 429104, 429105, 429106, 429107, 429108, 429109, 429110, 429111, 429112, 429113, 429114, 429115, 429116, 429117, 429118, 429119, 429120]`

| condition | captured | rate | 95% CI | median s | failures |
|---|---:|---:|---|---:|---|
| nominal | 240/300 | 80.0% | 75.1–84.1% | 8.57 | {'visibility': 60} |
| delay1 | 184/300 | 61.3% | 55.7–66.7% | 8.48 | {'visibility': 115, 'timeout': 1} |
| delay2 | 89/300 | 29.7% | 24.8–35.1% | 8.30 | {'visibility': 211} |
| gust | 224/300 | 74.7% | 69.5–79.3% | 8.62 | {'visibility': 76} |
| noise1 | 199/300 | 66.3% | 60.8–71.4% | 8.46 | {'visibility': 101} |
| gimbal_low | 240/300 | 80.0% | 75.1–84.1% | 8.57 | {'visibility': 60} |
| init120 | 212/300 | 70.7% | 65.3–75.5% | 7.65 | {'visibility': 88} |
| target110 | 212/300 | 70.7% | 65.3–75.5% | 16.44 | {'visibility': 62, 'timeout': 22, 'speed': 4} |

**Combined:** 1600/2400 = 66.7% (95% CI 64.8–68.5%)
