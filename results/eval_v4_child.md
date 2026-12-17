| strategy | n | found ≤30m | ≤60m | ≤120m | ≤240m | median find | calls | cost/incident | true / false sightings |
|---|---|---|---|---|---|---|---|---|---|
| canvass | 60 | 33% | 50% | 62% | 68% | 54 min | 0 | $0.00 | 0.0 / 0.0 |
| broadcast | 60 | 30% | 45% | 53% | 57% | 94 min | 2194 | $15.36 | 0.0 / 0.0 |
| broadcast_bayes | 60 | 57% | 83% | 88% | 90% | 28 min | 2194 | $15.36 | 0.0 / 0.0 |
| searchlight | 60 | 62% | 90% | 93% | 97% | 24 min | 345 | $33.89 | 4.3 / 7.5 |
| combined | 60 | 72% | 95% | 98% | 98% | 24 min | 2495 | $45.04 | 4.3 / 6.2 |

Paired comparison (same incidents):
- searchlight vs broadcast: found-within-1h 90% vs 45%, difference +45% (95% CI +30% to +58%); searchlight faster in 77% of incidents
- searchlight vs broadcast_bayes: found-within-1h 90% vs 83%, difference +7% (95% CI -2% to +17%); searchlight faster in 52% of incidents
- broadcast_bayes vs broadcast: found-within-1h 83% vs 45%, difference +38% (95% CI +23% to +53%); broadcast_bayes faster in 67% of incidents
- searchlight vs canvass: found-within-1h 90% vs 50%, difference +40% (95% CI +27% to +53%); searchlight faster in 77% of incidents
- combined vs broadcast: found-within-1h 95% vs 45%, difference +50% (95% CI +37% to +63%); combined faster in 77% of incidents

Calibration (searchlight posterior, 148 checkpoints): truth inside the 50% region 20% of the time (ideal 50%), inside the 90% region 66% (ideal 90%).

300 runs in 1597s
