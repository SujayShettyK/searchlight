# Searchlight: method

This note states the model, the inference algorithm and the decision rules exactly as implemented, with the literature each piece comes from. Code paths are in brackets.

## 1. Problem

A person with dementia was last seen at point $x_0$ at time $0$. Searchlight places phone calls $c = 1, 2, \dots$ to businesses $p$ in the street network and dispatches police units. Each call returns a report $y_c$. The goal is to locate the person as early as possible, in particular within the first hour. Within 24 hours, mortality rises sharply (Koester 1998: 0% deaths when found within 12 h, 20% after 12 h, 32% after 24 h).

## 2. State-space model

**State.** The latent state is the person's *trajectory* $X_{0:t}$ on a directed street graph $G = (V, E)$, built from OpenStreetMap at a 3.5 km radius, with 194k directed segments [`geo/`]. A position is $(e, s)$: an edge $e$ and an offset $s \in [0, \ell_e]$.

**Dynamics** [`engine/motion.py`]. Each simulated person carries the following quantities.

- Walking speed $v \sim \mathrm{LogNormal}(\log 0.72, 0.27^2)$ m/s, matching the usual pace in mild dementia, 0.74 ± 0.19 m/s (Allali et al. 2016).
- A stopping hazard $\lambda_s \sim \mathrm{LogNormal}(\log 0.012, 1.3^2)$ per minute. This is heterogeneous across people, consistent with "half mobile for less than an hour" (Koester 2008).
- A rest process with hazard $\lambda_r$ and exponential rest durations.
- An optional destination $g$. The family may name places (Herbert Protocol); unnamed destinations are drawn at a log-normal distance in a uniform direction, which marginalises over "he was heading somewhere".

At each intersection the next edge $e'$ after edge $e$ is chosen by

$$
P(e' \mid e, g) \propto \exp\!\big(\kappa \cos\theta_{e \to e'} - \beta_u \mathbb{1}[e' = \bar e] + \beta_g \cos(\phi_{e'} - \phi_{\to g})\big),
$$

where $\theta$ is the turn angle, $\bar e$ the reverse edge, and $\phi$ bearings. This encodes the documented tendency to keep going in one direction and rarely turn back (median deviation 23°, Koester 2008). Sampling uses the Gumbel-max trick, vectorised over all particles.

**Calibration** [`scripts/calibrate.py`, `docs/calibration.md`]. $(\kappa, \text{destination share}, \text{destination scale}, \lambda_s)$ are fit jointly by simulation to two sets of targets: the urban ISRID distance quantiles (25% ≤ 0.3 km, 50% ≤ 1.1 km; 53% of people on foot within 1 mile) and mobility time (median ≈ 40–60 min). This is likelihood-free moment matching on the real street graph.

## 3. Observation models

All reports are evaluated on whole trajectories. Let $\tau_p(X; a, b)$ be the time trajectory $X$ spends within the view radius $r_p$ of place $p$ during $[a, b]$, computed with a spatial hash in $O(WP)$ [`engine/exposure.py`].

**Detection** follows Koopman's (1946) exponential detection function, with a ceiling for distracted witnesses:

$$
\mathrm{POD}_k(\tau) = \pi_k \left(1 - e^{-\tau/\tau_k}\right),
$$

with separate $(\pi_k, \tau_k)$ for recall, looking now, camera review, watching, and photo.

**"Not seen"** (a witness checked $[a, b]$ and noticed nothing):

$$
L(X) = 1 - \mathrm{POD}_k\big(\tau_p(X; a, b)\big).
$$

"Not seen" lowers the probability near $p$ only in proportion to how likely the witness was to notice.

**"Seen"**, with clutter. A witness reports someone matching the description at about time $t_s \pm \sigma$, optionally heading $\phi$. Write $F$ for the reported features. This is the probabilistic data association (PDA) form with a false-alarm rate $\alpha$ (Bar-Shalom & Tse 1975):

$$
P(y \mid X) \;\propto\; 1 + \mathrm{POD}\big(\tau_p(X; t_s \pm 2\sigma)\big)\, D(X)\, \Big(\frac{\Lambda(F)}{\alpha} - 1\Big),
$$

where

$$
\Lambda(F) = \prod_a \frac{P(F_a \mid \text{subject})}{P(F_a \mid \text{mistaken report})}
$$

is a naive-Bayes feature likelihood ratio built from witness accuracy, against street base rates $b_a$ in the denominator.

**Mistaken reports are not random passers-by.** A witness who reports someone by mistake does so because that person resembled the description, so a mistaken report is not a random passer-by. With street base rates alone, a look-alike seen elsewhere scores as strong evidence (for "male, over 75": $\Lambda \approx 17$). The engine models this in two ways:

1. **Look-alike denominator** (`clutter_match` = $q$). Each feature of a mistaken report matches the description with probability $q$ and otherwise follows base rates: $P(F_a = v \mid \text{mistaken}) = q\,[v = \text{described}_a] + (1-q)\,b_a(v)$. With $q = 0.5$, the example above drops to $\Lambda \approx 1.7$.
2. **Learned false-alarm rate** (`false_alarm_prior`). Each particle carries its own $\alpha_i$, logit-normal a priori (median 5%, sd 1 on the logit scale), refreshed by Liu–West shrinkage like the other static parameters. Recall answers then use $P(\text{no} \mid X_i, \alpha_i) = (1 - \mathrm{POD}_i)(1 - \alpha_i)$ and $P(\text{seen} \mid X_i, \alpha_i) = \alpha_i + \mathrm{POD}_i D_i (\Lambda(F) - \alpha_i)$, so sightings that no single path explains raise $\alpha$ and weaken each other.

On the 30 development incidents per profile (seeds 1000–1029, never the held-out set), with planned police routes, turning both on left speed and calibration unchanged within noise (Harold: faster in 13 runs, slower in 14; Leo: faster in 18, slower in 11; share of true positions in the posterior's outer fifth over the first 30 minutes: 26% → 26% and 36% → 34%). They are on by default because the model is better founded: without them a single matching "yes" could multiply a path's odds by over 1,000. `clutter_match=0.0, false_alarm_prior=None` gives the earlier engine.

The direction factor

$$
D(X) = \frac{e^{\kappa_d \cos(h_X(t_s) - \phi)}}{I_0(\kappa_d)}
$$

is a von Mises density relative to uniform, so its mean is 1. Because of the "1 +" term, a single false sighting can never rule out the true trajectory.

**Officer sweep (time-synchronous).** A unit drives along the streets and looks every $\delta = 2.5$ s, from positions $o_j$ at times $t_j$, without finding the person:

$$
L(X) = \exp\Big(-\lambda \delta \sum_j \mathbb{1}\big[\lVert X(t_j) - o_j \rVert \le r\big]\Big),
$$

where $X(t_j)$ is the trajectory interpolated between filter steps, $r = 40$ m, and $\lambda$ is the detection rate in view (Koopman's exponential detection). $\lambda$ is set from a sweep width: the expected width of street a passing unit clears, $W = \int P(\text{spot} \mid x)\,dx$ with $P(\text{spot} \mid x) = 1 - e^{-\lambda \cdot 2\sqrt{r^2 - x^2}/v}$ for a pass at lateral distance $x$ and speed $v$. We take $W = 1.8 \times 30$ m $= 54$ m: Koester et al. (2014) convert the distance at which searchers detect a subject into sweep width with a factor of 1.8 in high visibility, and 30 m is our assumption for an officer in a slow car recognising someone who matches a description. No study measures it for police on city streets, so it is varied: with $W = 30$ m or $75$ m instead of 54 m, Searchlight's lead over today's robocall within an hour stays between +42 and +57 points on the held-out incidents (`results/sensitivity_sweep_width.md`). A unit driving straight past someone on the street then spots them 78% of the time ($\lambda = 0.14$/s, $v = 7.5$ m/s). Units follow the shortest route on the street graph (OpenStreetMap's walk network, so officers may also search paths on foot), at 6 m/s straight-line progress times a typical urban route detour of 1.25 (Ballou, Rahardja & Sakai 2002; Giacomin & Levinson 2015). Earlier versions moved units in straight lines across blocks and looked once per 15 s with $q = 0.5$, which let a unit "pass" someone it could not have seen and gave a pass straight by them only a 46% chance.

Failed searches are evidence. This is the core of Bayesian search theory (Koopman 1946; Stone 1975), and how the AF447 wreck was located (Stone et al., *Statistical Science* 2014).

**Robustness.** Likelihoods may be tempered as $L^{\eta}$ with $\eta \le 1$ (coarsened posterior, Miller & Dunson, *JASA* 2019). $\eta$ is chosen only on training incidents; currently $\eta = 1$.

## 4. Inference: trajectory SMC with resample-move [`engine/filter.py`]

The posterior over trajectories $\pi_t(X_{0:t}) \propto p(X_{0:t}) \prod_c L_c(X_{0:t})$ is represented by $P$ weighted particles, each holding its full path. Retrospective reports ("ten minutes ago", "camera since 3 pm") are therefore exact: they reweight paths, which moves the present.

**Path degeneracy.** Resampling makes particles share a few ancestral paths (Kitagawa 1996; Andrieu, Doucet & Holenstein 2010). A later report about a past place may then find no particle that passed it, and the report is silently lost. We observed exactly this in diagnosis.

**Resample-move** (Gilks & Berzuini, *JRSS-B* 2001). After each resampling, particles are equally weighted samples from $\pi_t$. For lags $\Delta \in \{10, 20, 30\}$ minutes, each particle proposes a new path segment from its stored state at $k_0 = t - \Delta$, simulated from the prior dynamics. It accepts with probability

$$
\alpha = \min\!\left(1, \prod_{c:\, W_c \cap [k_0, t] \neq \emptyset} \frac{L_c(X')}{L_c(X)}\right).
$$

The proposal is the prior transition kernel conditioned on $X_{0:k_0}$, so prior terms cancel and the move leaves $\pi_t$ invariant. Only reports whose time window overlaps the re-simulated segment enter the ratio.

Static per-particle parameters (speed, stopping hazard) are refreshed with Liu & West (2001) kernel shrinkage in log space:

$$
\theta' = a\theta + (1 - a)\bar\theta + \mathcal{N}(0, h^2 V), \qquad a = \frac{3\delta - 1}{2\delta}, \quad h^2 = 1 - a^2.
$$

This preserves the mean and variance of the parameter distribution.

**Verified** [`tests/test_engine.py`].
- A 3,000-particle filter that resamples and rejuvenates after every report matches a 120,000-particle importance sampler that never resamples: 0.860 ± 0.011 vs 0.859, with 78% acceptance.
- Rejuvenation restores more than 3× as many distinct past paths.

## 5. Decisions

**Which places to call** [`engine/planner.py`]. For candidate place $m$ and particle $i$, the chance that a call detects the person is

$$
d_{mi} = p^{\text{answer}}_m \left[1 - \big(1 - \mathrm{POD}_{\text{rec}}\big)\big(1 - p^{\text{cam}}_m \mathrm{POD}_{\text{cam}}\big)\big(1 - \mathrm{POD}_{\text{watch}}(\hat\tau_{mi})\big)\right],
$$

where $\hat\tau_{mi}$ is the *predicted* future exposure from forward rollouts, since shops ahead of him are asked to watch. A batch $S$ maximises

$$
F(S) = \sum_i w_i \Big[1 - \prod_{m \in S} (1 - d_{mi})\Big].
$$

$F$ is monotone submodular, so greedy selection is within $(1 - 1/e)$ of optimal (Nemhauser, Wolsey & Fisher 1978). Applied after each observation it is the adaptive greedy policy, which is near-optimal for adaptive-submodular objectives (Golovin & Krause, *JAIR* 2011). Calls already in flight discount $w$ the same way, so planning runs continuously rather than in rigid waves. Each business is reached at most once, and a call is placed only if its marginal gain is at least 0.002.

**Where officers go** [`engine/planner.py`]. Optimal search for a moving target, in the receding-horizon form the US Coast Guard's SAROPS uses with a particle filter (Koopman 1946; Stone 1975; Kratzke, Stone & Frost 2010). Every cycle the particle cloud is rolled forward over the next $H = 5$ minutes. A candidate route follows the shortest streets to a waypoint at the unit's speed and holds there. Its value is the probability of spotting the person within the horizon, under the same detection model as the sweep evidence:

$$
G(\text{route}) = \sum_i w_i \Big[1 - (1 - p)^{n_i(\text{route})}\Big],
$$

where $n_i$ is the number of looks (every 2.5 s) at which the route is within 40 m of particle $i$'s future path, interpolated between steps, and $p = 1 - e^{-\lambda \delta}$. The cloud is thinned to 1,000 particles by systematic resampling for this step. Candidate waypoints are interception points: for particles drawn by weight, the first future position the unit could reach in time, so a unit aims where the person will be rather than where he was. Units are assigned one at a time, each against the probability the units before it miss ($w_i \leftarrow w_i (1-p)^{n_i}$); units guarding a confirmed tip go first. The joint objective is monotone submodular in the set of routes, so this greedy assignment is within $(1 - 1/e)$ of the best joint plan. Each unit's current target is always a candidate, so plans change only when a better one appears. Each unit's path since the last cycle is folded back into the posterior as an officer-sweep report (§3).

The earlier policy, Thompson sampling (each unit's target a draw from the posterior), stays available as `officer_policy="thompson"` for comparison.

## 6. Evaluation protocol [`sim/`]

- **Independent truth.** The person in simulation follows different mechanics from the engine: exact shortest-path travel toward a hidden destination with random detours, or a correlated random walk. Its parameters come from wider ranges, calibrated to the same literature. The engine is never graded on its own assumptions.
- **Witness misspecification.** Each place has hidden traits: whether it answers, has a camera, how attentive staff are (×0.6–1.3 on the engine's assumed detection), its false-sighting rate (1–6%), and whether watchers really call back. The engine never sees these.
- **Paired design.** Every strategy faces identical incidents (truth, witnesses, officer start). Differences use paired bootstrap 95% intervals.
- **Controls.**
  - *broadcast*: today's one-way robocall.
  - *broadcast_bayes*: the same robocall, but its tips feed this engine and officers follow it. This separates the value of two-way calls from the value of better officer placement.
  - *canvass*: officers only.
- **Calibration.** At 10-minute checkpoints we record the probability integral transform of the truth's distance to the posterior mean. For a calibrated posterior, the share of PIT values at or below 0.5 should be 0.5.
- **Ceiling.** The probability that some business could have noticed the person within the first hour if every business had been watching from the start. This bounds how many cases phone calls alone can resolve.
- **Belief score.** Time to find depends on where officers happen to drive, so with 30 incidents two engines look alike. Engine changes are judged on the belief itself: every minute, the posterior mass within 150 m of the truth, as a log score, paired by incident with a bootstrap interval (60 incidents per profile). Finds are reported alongside.
- **Train/test split.** Development and diagnosis use seeds 1000–1029. Headline numbers use held-out seeds 3000–3059, never inspected during development (2000–2059 was the test set of an earlier engine version and is now spent).

### Tried and not adopted

Each was tested on development seeds (1000–1029 for tempering, 1000–1059 for the rest) against the engine as shipped (belief score change, 95% interval; share found within an hour).

| Change | Dementia | Child |
|---|---|---|
| Tempered likelihoods (power 0.7) | worse: ever found 93% → 80% | not run |
| Rest length per person, $\mu_r \sim \mathrm{LogNormal}(\log 180\,\mathrm{s}, 0.8^2)$ | +0.14 (−0.05 to +0.32); 83% → 82% | −0.04 (−0.21 to +0.13); 85% → 77% |
| Turning habit per person, $\kappa \sim \mathrm{LogNormal}(\log 2, 0.5^2)$ | +0.03 (−0.22 to +0.25); 83% → 78% | +0.15 (−0.14 to +0.42); 85% → 83% |

Neither motion change helps both profiles, so both stay switched off (`MotionParams.rest_mean_log_sigma`, `turn_kappa_log_sigma`).

## 7. Limits

- Only walking is modelled; vehicle and transit cases (10–27% of real cases) are out of scope.
- Witness detection probabilities have no published measurement. They are assumptions, deliberately perturbed in simulation, with sensitivity runs.
- A person who leaves the street he was seen on and then sits still for a long time can drop out of the belief until new evidence arrives (seen in the demo incident: a 16-minute rest after two turns). Per-person rest and turning parameters did not fix it overall (above).
- This is a calibrated simulation, not a field trial.
