# B42 stress — fixed-wing 25 cm first-entry

Source: `runs/b42_large_stress/validation.json`

| condition | n | captured | rate | 95% CI | median s | mean min dist | failures |
|---|---:|---:|---:|---|---:|---:|---|
| wind10 | 300 | 280 | 93.3% | [89.9, 95.6] | 8.52 | 0.177 | position:18, bounds:2 |
| wind20 | 300 | 248 | 82.7% | [78.0, 86.5] | 8.57 | 0.209 | position:41, bounds:11 |
| gust | 300 | 272 | 90.7% | [86.8, 93.5] | 8.6 | 0.789 | position:22, bounds:5, speed:1 |
| roll20 | 300 | 296 | 98.7% | [96.6, 99.5] | 8.55 | 0.163 | position:3, bounds:1 |
| pitch20 | 300 | 276 | 92.0% | [88.4, 94.6] | 8.79 | 0.183 | position:19, bounds:5 |
| yaw30 | 300 | 54 | 18.0% | [14.1, 22.7] | 10.75 | 9.842 | bounds:191, position:47, speed:8 |
| offset2 | 300 | 284 | 94.7% | [91.5, 96.7] | 8.65 | 0.171 | position:14, bounds:2 |
| mixed_combo | 300 | 52 | 17.3% | [13.5, 22.0] | 7.77 | 0.700 | bounds:82, position:164, timeout:2 |
| mixed_hard | 300 | 28 | 9.3% | [6.5, 13.2] | 16.14 | 5.669 | bounds:101, speed:42, position:49, timeout:80 |
| mixed_high | 300 | 47 | 15.7% | [12.0, 20.2] | 10.6 | 0.972 | bounds:68, position:180, speed:5 |
| complex_hard | 120 | 24 | 20.0% | [13.8, 28.0] | 16.05 | 8.261 | speed:18, bounds:24, position:41, timeout:13 |
| evasive_degraded | 60 | 15 | 25.0% | [15.8, 37.2] | 9.46 | 0.524 | position:35, bounds:9, speed:1 |
| evasive_hard | 60 | 4 | 6.7% | [2.6, 15.9] | 20.090000000000003 | 4.605 | position:28, timeout:8, speed:13, bounds:7 |
| weave_hard | 60 | 6 | 10.0% | [4.7, 20.1] | 10.05 | 11.871 | position:18, speed:18, bounds:11, timeout:7 |
| break_hard | 60 | 7 | 11.7% | [5.8, 22.2] | 7.94 | 25.821 | speed:34, timeout:3, position:11, bounds:5 |
| pop_hard | 60 | 8 | 13.3% | [6.9, 24.2] | 16.99 | 8.129 | bounds:17, speed:15, position:12, timeout:8 |
