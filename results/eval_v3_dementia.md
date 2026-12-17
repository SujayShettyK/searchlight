| strategy | n | found ≤30m | ≤60m | ≤120m | ≤240m | median find | calls | cost/incident | true / false sightings |
|---|---|---|---|---|---|---|---|---|---|
| canvass | 60 | 2% | 13% | 30% | 47% | >4h | 0 | $0.00 | 0.0 / 0.0 |
| broadcast | 60 | 2% | 27% | 37% | 55% | 196 min | 2194 | $15.36 | 0.0 / 0.0 |
| broadcast_bayes | 60 | 8% | 57% | 77% | 85% | 58 min | 2194 | $15.36 | 0.0 / 0.0 |
| searchlight | 60 | 25% | 72% | 85% | 87% | 37 min | 309 | $30.60 | 4.5 / 6.2 |
| combined | 60 | 17% | 82% | 90% | 95% | 36 min | 2493 | $44.69 | 4.0 / 6.1 |

Paired comparison (same incidents):
- searchlight vs broadcast: found-within-1h 72% vs 27%, difference +45% (95% CI +30% to +60%); searchlight faster in 80% of incidents
- searchlight vs broadcast_bayes: found-within-1h 72% vs 57%, difference +15% (95% CI +3% to +28%); searchlight faster in 68% of incidents
- broadcast_bayes vs broadcast: found-within-1h 57% vs 27%, difference +30% (95% CI +17% to +43%); broadcast_bayes faster in 68% of incidents
- searchlight vs canvass: found-within-1h 72% vs 13%, difference +58% (95% CI +43% to +72%); searchlight faster in 80% of incidents
- combined vs broadcast: found-within-1h 82% vs 27%, difference +55% (95% CI +43% to +67%); combined faster in 88% of incidents

Calibration (searchlight posterior, 280 checkpoints): truth inside the 50% region 28% of the time (ideal 50%), inside the 90% region 57% (ideal 90%).

300 runs in 3634s
