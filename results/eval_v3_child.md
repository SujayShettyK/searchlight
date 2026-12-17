| strategy | n | found ≤30m | ≤60m | ≤120m | ≤240m | median find | calls | cost/incident | true / false sightings |
|---|---|---|---|---|---|---|---|---|---|
| canvass | 60 | 15% | 27% | 37% | 45% | >4h | 0 | $0.00 | 0.0 / 0.0 |
| broadcast | 60 | 18% | 32% | 38% | 48% | >4h | 2194 | $15.36 | 0.0 / 0.0 |
| broadcast_bayes | 60 | 32% | 58% | 77% | 83% | 48 min | 2194 | $15.36 | 0.0 / 0.0 |
| searchlight | 60 | 37% | 73% | 87% | 95% | 35 min | 442 | $43.33 | 4.9 / 9.5 |
| combined | 60 | 60% | 83% | 87% | 92% | 26 min | 2573 | $52.54 | 4.4 / 7.8 |

Paired comparison (same incidents):
- searchlight vs broadcast: found-within-1h 73% vs 32%, difference +42% (95% CI +25% to +57%); searchlight faster in 77% of incidents
- searchlight vs broadcast_bayes: found-within-1h 73% vs 58%, difference +15% (95% CI +2% to +28%); searchlight faster in 57% of incidents
- broadcast_bayes vs broadcast: found-within-1h 58% vs 32%, difference +27% (95% CI +10% to +43%); broadcast_bayes faster in 60% of incidents
- searchlight vs canvass: found-within-1h 73% vs 27%, difference +47% (95% CI +33% to +60%); searchlight faster in 83% of incidents
- combined vs broadcast: found-within-1h 83% vs 32%, difference +52% (95% CI +35% to +67%); combined faster in 72% of incidents

Calibration (searchlight posterior, 301 checkpoints): truth inside the 50% region 36% of the time (ideal 50%), inside the 90% region 80% (ideal 90%).

300 runs in 1835s
