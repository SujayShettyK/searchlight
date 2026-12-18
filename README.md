# Searchlight

**When a person with dementia or a child with autism wanders off on foot, Searchlight calls every shop, gas station and bus depot around them at once. It really talks with whoever answers, and every answer updates where the person probably is.**

**Try it:** open the [live demo](https://searchlight-271536717506.us-central1.run.app), enter your phone number and press Start. In about 20 seconds one shop's call rings you, or leave the number empty and answer in the browser. **Watch:** [the demo video](https://www.youtube.com/watch?v=aSIqa1sH8L4), under 3 minutes.

Today the phone alert for a missing person is a one-way recorded robocall: "if you see him, call the police." Searchlight turns the phone network into a search network that listens:

1. **Calls hundreds of nearby businesses in parallel.** An AI holds a real two-way conversation on each line through Twilio ConversationRelay, gets through phone menus, and leaves a voicemail when a machine answers.
2. **Treats every answer as evidence.**
   - "Yes, ten minutes ago, heading north" is a sighting.
   - "No" means *not seen*, not *not there*. It only lowers the probability near that shop, in proportion to how likely the clerk was to notice.
   - "Our camera shows nobody since 3pm" updates his whole possible route, so it changes where he probably is *now*.
3. **Decides who to call next.** The next calls go to the places that maximise the chance of a sighting, including shops he will probably pass soon, which are asked to keep watch.
4. **Sends officers to where the person will most likely be in the next few minutes,** on a live map.

## Why it matters

> On 60 fresh simulated incidents for each kind of case, Searchlight found the person within an hour in **88%** (older adult with dementia) and **90%** (child with autism) of cases, against **45%** for today's robocall in both. Run together with the robocall, it reached **92%** and **95%**: 7 to 11 times fewer people still missing after an hour (paired, see [Evaluation](#evaluation)).

- Most people with dementia will wander at some point. Among those not found within a day, a large share come to harm (Koester 1998: 0% deaths when found within 12 h, 32% after 24 h).
- About 35% of finds are made by bystanders, not searchers (Koester 1998). Among drivers, only 2.3% were found by the public *because of an alert* (Rowe et al. 2012). One-way alerts rarely turn bystanders into searchers.

## How it works

![How one search runs](docs/architecture.png)

| Part | Where |
|---|---|
| Street graph and real business locations (OpenStreetMap) | `geo/` |
| Particle filter (resample-move), detection models, planner | `engine/` |
| The mathematics, with citations | `docs/method.md` |
| Call agent, ConversationRelay protocol, server | `live/` |
| Simulator: ground-truth walker, witnesses, officers, evaluation | `sim/` |
| Where every number comes from | `docs/calibration.md` |
| Twilio facts the design depends on | `docs/twilio-spec.md` |

## Evaluation

The simulator runs the **same engine** used live against an independent ground-truth walker, which uses different movement mechanics calibrated to the same published data. Witnesses have hidden attentiveness, false-sighting rates and camera coverage that the engine never sees. Every strategy faces the same incidents (paired comparison):

- **canvass:** officers only.
- **broadcast:** today's one-way robocall (~1,000 calls a minute, businesses and homes).
- **broadcast_bayes:** a control. It is the robocall, but tips feed the same probabilistic engine and officers follow it. This separates the value of two-way calls from the value of smarter officers.
- **searchlight:** two-way calls, as described above.
- **combined:** searchlight plus the robocall.

### Results (held-out test: 60 fresh incidents per profile, 3.5 km of San Francisco, 3,720 real businesses)

These incidents (seeds 3000–3059) were never used during development. Every strategy faced the same incidents. Police units drive along the streets and spot someone they pass on the street about 4 times in 5 (`docs/method.md` §3).

**Older adult with dementia**

| Method | Found ≤ 30 min | ≤ 1 h | ≤ 2 h | ≤ 4 h | Median time to find | Calls | Phone cost |
|---|---|---|---|---|---|---|---|
| Officers only | 15% | 37% | 57% | 63% | 84 min | 0 | $0 |
| One-way robocall (today) | 8% | 45% | 65% | 72% | 75 min | 2,194 | $15 |
| Robocall + this engine (control) | 13% | 82% | 87% | 88% | 37 min | 2,194 | $15 |
| **Searchlight** | **28%** | **88%** | 92% | 93% | **33 min** | 264 | $26 |
| **Searchlight + robocall** | **37%** | **92%** | **97%** | **98%** | **32 min** | 2,432 | $39 |

**Child with autism**

| Method | Found ≤ 30 min | ≤ 1 h | ≤ 2 h | ≤ 4 h | Median time to find | Calls | Phone cost |
|---|---|---|---|---|---|---|---|
| Officers only | 33% | 50% | 62% | 68% | 54 min | 0 | $0 |
| One-way robocall (today) | 30% | 45% | 53% | 57% | 94 min | 2,194 | $15 |
| Robocall + this engine (control) | 57% | 83% | 88% | 90% | 28 min | 2,194 | $15 |
| **Searchlight** | **62%** | **90%** | 93% | 97% | **24 min** | 345 | $34 |
| **Searchlight + robocall** | **72%** | **95%** | **98%** | **98%** | **24 min** | 2,495 | $45 |

Paired differences in "found within 1 hour", with bootstrap 95% confidence intervals:
- **Searchlight vs today's robocall: +43 points** (+30 to +57) for dementia and **+45** (+30 to +58) for the child. Within 30 minutes: +20 (+7 to +33) and +32 (+18 to +47).
- **Searchlight + robocall vs robocall alone: +47 points** (+33 to +60) and **+50** (+37 to +63).
- **Miss rates within one hour:** today's method misses 55% in both cases; Searchlight + robocall misses 8% and 5%, **7 and 11 times fewer**.
- **What the two-way calls add on their own.** The control runs the same engine and officers on robocall tips. It gets most of the way: the engine directing the police is the larger part of the gain. Searchlight's two-way calls add +7 points within an hour in both cases (intervals +0 to +15 and −2 to +17, so not clear on 60 incidents) and, for dementia, **+15 points within 30 minutes** (+5 to +27), with 8 times fewer calls.

**Sensitivity to the police assumption.** How well an officer spots someone is assumed (sweep width 54 m). With a worse (30 m) or better (75 m) officer, Searchlight still beats today's robocall by +48 / +57 and +42 / +42 points within an hour (dementia / child, all intervals well above zero). The two-way calls add +15 / +10 and +10 / +10 over the control: most when police are worse at spotting people. Data: `results/sensitivity_sweep_width.md`, `scripts/sensitivity_sweep_width.py`.

**Calibration.** Averaged per incident, the true position fell inside the posterior's 50% region 58% (dementia) and 42% (child) of the time, and inside the 90% region 89% and 85% (ideal 50% and 90%). Pooled over every 10-minute checkpoint the figures drop to 22% / 51% and 20% / 66%: the few searches that run for hours after losing the person supply most checkpoints, and there the belief is confidently wrong (see [Honest limits](#honest-limits)). Raw data: `results/eval_v4_*.json` and `.md`. The previous police model (straight lines across blocks, a 46% chance on a close pass) is in `results/eval_v3_*`.

### Levers outside the algorithm (earlier engine and police model, held-out seeds 2000–2059, paired)

| Change | Found within 1 h | Difference (95% CI) |
|---|---|---|
| **Family starts Searchlight at minute 5** (pre-registered profile, one tap) instead of ~20 via police intake, Searchlight | 73% → **83%** | **+10** (0 to +20) |
| Same, Searchlight + robocall | 87% → **93%** (median 27 min) | +7 (−2 to +17) |
| 5 calls/second and 100 lines instead of 1 call/second and 40 lines, Searchlight | 73% → 77% | +3 (−8 to +15) |
| Same, Searchlight + robocall | 87% → 75% | **−12** (−23 to −2) |

- **Starting early is the biggest lever.** With a family-triggered start, 7% of people are still missing after one hour, against 72% today: **10.8× fewer**. After four hours it is 1.7%.
- **More calling capacity does not help, and with the robocall it hurt.** A follow-up on training incidents ruled out the obvious explanation, losing adaptivity to big batches. Replanning every 30 s or every 15 s instead of every 60 s also did *not* help: 70% and 77% vs 83% within an hour, while placing 30–50% more calls (`results/exp_cadence.*`). The likelier cause is that more calls bring more false sightings. Defaults stay at 1 call per second with 60-second planning.
- Data: `results/ablation_*.json`.

### How we got here (development history, training incidents only)

v1 was **overconfident**: the 50% region covered the truth 22% of the time and the 90% region 57%. A diagnosis on training incidents (`scripts/diagnose.py`) traced this to *path degeneracy*: resampled particles shared a few ancestral paths, so real sightings about the past landed where no particle had been and were silently lost. The fixes, all in `docs/method.md`:
1. Resample-move MCMC (Gilks & Berzuini 2001), with an exact Metropolis–Hastings test, verified against a 40× larger exact sampler.
2. Liu & West (2001) shrinkage for per-person parameters.
3. A joint calibration of distance travelled *and* time spent moving.
4. Failed officer searches folded back in as time-synchronous evidence (Koopman; Stone).
5. Officers routed by receding-horizon optimal search (Koopman; Stone; the Coast Guard's SAROPS), aiming where the person will be in five minutes. On training incidents this lifted the child found within 30 minutes from 40% to 57%.
6. Mistaken sightings modelled as look-alikes, with a false-alarm rate learned during the search.
7. Police that drive along the streets and look every 2.5 s, with a detection rate set from a sweep width (Koester et al. 2014). Before, units cut straight across blocks and could "pass" someone they could not have seen.

On training incidents, "the engine lost him" failures went from 4 in 20 to 0 in 20.

## Honest limits

- Only walking is modelled. About 10–27% of real cases involve a car or public transport.
- How likely shop staff are to notice someone has no published measurement. The engine's assumptions are deliberately wrong by a random factor in simulation, and sensitivity runs vary them.
- A person who leaves the street they were seen on and then sits still for a long time can drop out of the belief until new evidence arrives. Those searches run long and are confidently wrong while they do (the pooled calibration above). Two model changes aimed at this were tested and not adopted (`docs/method.md`).
- How likely an officer is to spot the person has no published measurement for city streets. The sweep width (54 m: about 4 in 5 on a close pass) is an assumption; officers search the walk network, which includes some paths a car can't use.
- The evaluation is a calibrated simulation, not a field trial.

## Run it

```bash
uv sync
uv run pytest
uv run python -m searchlight.sim.evaluate --n 60          # the evaluation
SEARCHLIGHT_VALIDATE_TWILIO=0 uv run uvicorn searchlight.live.server:app --port 8080 --env-file .env
# http://localhost:8080/family : a family profile and one-tap start
# http://localhost:8080        : the live search map (or press "Start search" for a sample incident)
```

**Demo mode.** The town's shops are simulated, because we don't phone real businesses about a made-up person. If a judge enters their phone number, their phone rings as one of the shops: a real call through Twilio ConversationRelay, answered by the Gemini agent. Maps are OpenFreeMap vector tiles (free, no API key).

Live phone calls also need `PUBLIC_URL`, `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN` and `TWILIO_FROM_NUMBER`. They also need Gemini on Vertex AI: `SEARCHLIGHT_VERTEX_PROJECT`, and `SEARCHLIGHT_GEMINI_MODEL` (list the available models with `scripts/list_models.py`).

## License

Code: Apache-2.0. The San Francisco street map and business locations in `data/towns/sf_big` come from OpenStreetMap (© OpenStreetMap contributors) under the ODbL; business names are replaced with made-up ones.
