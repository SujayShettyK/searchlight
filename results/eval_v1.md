| strategy | n | found ≤30m | ≤60m | ≤120m | ≤240m | median find | calls | cost/incident | true / false sightings |
|---|---|---|---|---|---|---|---|---|---|
| canvass | 60 | 2% | 22% | 32% | 47% | >4h | 0 | $0.00 | 0.0 / 0.0 |
| broadcast | 60 | 3% | 30% | 43% | 50% | >4h | 2197 | $15.38 | 0.0 / 0.0 |
| broadcast_bayes | 60 | 10% | 38% | 50% | 50% | >4h | 2197 | $15.38 | 0.0 / 0.0 |
| searchlight | 60 | 13% | 57% | 67% | 67% | 46 min | 306 | $30.09 | 5.1 / 6.9 |
| combined | 60 | 17% | 63% | 75% | 75% | 44 min | 2483 | $43.40 | 5.4 / 6.0 |

Paired comparison (same incidents):
- searchlight vs broadcast: found-within-1h 57% vs 30%, difference +27% (95% CI +10% to +43%); searchlight faster in 55% of incidents
- searchlight vs broadcast_bayes: found-within-1h 57% vs 38%, difference +18% (95% CI +5% to +33%); searchlight faster in 52% of incidents
- broadcast_bayes vs broadcast: found-within-1h 38% vs 30%, difference +8% (95% CI -7% to +23%); broadcast_bayes faster in 33% of incidents
- searchlight vs canvass: found-within-1h 57% vs 22%, difference +35% (95% CI +18% to +52%); searchlight faster in 58% of incidents
- combined vs broadcast: found-within-1h 63% vs 30%, difference +33% (95% CI +17% to +50%); combined faster in 60% of incidents

Calibration (searchlight posterior, 510 checkpoints): truth inside the 50% region 22% of the time (ideal 50%), inside the 90% region 57% (ideal 90%).

300 runs in 2928s
