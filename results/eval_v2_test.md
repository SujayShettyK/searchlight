| strategy | n | found ≤30m | ≤60m | ≤120m | ≤240m | median find | calls | cost/incident | true / false sightings |
|---|---|---|---|---|---|---|---|---|---|
| canvass | 60 | 5% | 25% | 38% | 52% | 220 min | 0 | $0.00 | 0.0 / 0.0 |
| broadcast | 60 | 2% | 28% | 47% | 55% | 136 min | 2200 | $15.40 | 0.0 / 0.0 |
| broadcast_bayes | 60 | 3% | 58% | 83% | 87% | 48 min | 2200 | $15.40 | 0.0 / 0.0 |
| searchlight | 60 | 18% | 73% | 82% | 87% | 41 min | 291 | $28.58 | 2.8 / 6.4 |
| combined | 60 | 22% | 87% | 95% | 97% | 38 min | 2474 | $42.22 | 3.4 / 6.0 |

Paired comparison (same incidents):
- searchlight vs broadcast: found-within-1h 73% vs 28%, difference +45% (95% CI +28% to +60%); searchlight faster in 75% of incidents
- searchlight vs broadcast_bayes: found-within-1h 73% vs 58%, difference +15% (95% CI +3% to +27%); searchlight faster in 65% of incidents
- broadcast_bayes vs broadcast: found-within-1h 58% vs 28%, difference +30% (95% CI +13% to +47%); broadcast_bayes faster in 67% of incidents
- searchlight vs canvass: found-within-1h 73% vs 25%, difference +48% (95% CI +35% to +62%); searchlight faster in 78% of incidents
- combined vs broadcast: found-within-1h 87% vs 28%, difference +58% (95% CI +43% to +72%); combined faster in 82% of incidents

Calibration (searchlight posterior, 304 checkpoints): truth inside the 50% region 47% of the time (ideal 50%), inside the 90% region 88% (ideal 90%).

300 runs in 2481s
