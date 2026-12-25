# B42 expanded — fixed-wing 25 cm first-entry

Source: `runs/b42_large_all.json`

| condition | n | captured | rate | 95% CI | median s | mean min dist | failures |
|---|---:|---:|---:|---|---:|---:|---|
| nominal | 300 | 296 | 98.7% | [96.6, 99.5] | 8.54 | 0.160 | position:3, bounds:1 |
| routine | 180 | 179 | 99.4% | [96.9, 99.9] | 8.5 | 0.161 | position:1 |
| complex | 120 | 114 | 95.0% | [89.5, 97.7] | 8.700000000000001 | 0.173 | position:5, bounds:1 |
| evasive | 60 | 30 | 50.0% | [37.7, 62.3] | 9.33 | 0.343 | position:22, bounds:7, speed:1 |
| weave | 60 | 51 | 85.0% | [73.9, 91.9] | 8.56 | 0.189 | bounds:2, position:7 |
| break | 60 | 36 | 60.0% | [47.4, 71.4] | 8.33 | 5.265 | position:7, bounds:7, speed:9, timeout:1 |
| pop | 60 | 48 | 80.0% | [68.2, 88.2] | 8.46 | 1.458 | bounds:6, position:4, speed:2 |
| init60 | 300 | 202 | 67.3% | [61.8, 72.4] | 13.01 | 70.022 | bounds:40, position:51, timeout:6, speed:1 |
| init80 | 300 | 299 | 99.7% | [98.1, 99.9] | 11.38 | 0.161 | position:1 |
| init120 | 300 | 231 | 77.0% | [71.9, 81.4] | 7.86 | 0.245 | position:53, bounds:16 |
| init125 | 300 | 192 | 64.0% | [58.4, 69.2] | 10.3 | 0.434 | position:82, bounds:18, speed:8 |
| target80 | 300 | 174 | 58.0% | [52.3, 63.4] | 7.140000000000001 | 0.337 | position:126 |
| target110 | 300 | 269 | 89.7% | [85.7, 92.6] | 16.46 | 0.899 | bounds:6, timeout:13, speed:5, position:7 |
| target120 | 300 | 34 | 11.3% | [8.2, 15.4] | 40.06 | 17.237 | timeout:225, speed:40, position:1 |
| delay1 | 300 | 247 | 82.3% | [77.6, 86.2] | 8.5 | 0.228 | position:45, bounds:8 |
| delay2 | 300 | 120 | 40.0% | [34.6, 45.6] | 8.31 | 0.417 | position:124, bounds:53, timeout:3 |
| delay3 | 300 | 59 | 19.7% | [15.6, 24.5] | 8.26 | 0.801 | position:130, bounds:97, speed:7, timeout:7 |
| noise1 | 300 | 254 | 84.7% | [80.2, 88.3] | 8.5 | 0.215 | position:40, bounds:6 |
| noise2 | 300 | 182 | 60.7% | [55.0, 66.0] | 8.46 | 0.286 | position:94, bounds:23, speed:1 |
| gimbal_low | 300 | 296 | 98.7% | [96.6, 99.5] | 8.54 | 0.160 | position:3, bounds:1 |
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
