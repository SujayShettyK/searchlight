| strategy | n | found ≤30m | ≤60m | ≤120m | ≤240m | median find | calls | cost/incident | true / false sightings |
|---|---|---|---|---|---|---|---|---|---|
| canvass | 60 | 15% | 37% | 57% | 63% | 84 min | 0 | $0.00 | 0.0 / 0.0 |
| broadcast | 60 | 8% | 45% | 65% | 72% | 75 min | 2194 | $15.36 | 0.0 / 0.0 |
| broadcast_bayes | 60 | 13% | 82% | 87% | 88% | 37 min | 2194 | $15.36 | 0.0 / 0.0 |
| searchlight | 60 | 28% | 88% | 92% | 93% | 33 min | 264 | $26.15 | 4.2 / 5.8 |
| combined | 60 | 37% | 92% | 97% | 98% | 32 min | 2432 | $38.86 | 3.6 / 5.4 |

Paired comparison (same incidents):
- searchlight vs broadcast: found-within-1h 88% vs 45%, difference +43% (95% CI +30% to +57%); searchlight faster in 77% of incidents
- searchlight vs broadcast_bayes: found-within-1h 88% vs 82%, difference +7% (95% CI -0% to +15%); searchlight faster in 60% of incidents
- broadcast_bayes vs broadcast: found-within-1h 82% vs 45%, difference +37% (95% CI +23% to +50%); broadcast_bayes faster in 70% of incidents
- searchlight vs canvass: found-within-1h 88% vs 37%, difference +52% (95% CI +37% to +65%); searchlight faster in 72% of incidents
- combined vs broadcast: found-within-1h 92% vs 45%, difference +47% (95% CI +33% to +60%); combined faster in 85% of incidents

Calibration (searchlight posterior, 158 checkpoints): truth inside the 50% region 22% of the time (ideal 50%), inside the 90% region 51% (ideal 90%).

300 runs in 36692s
