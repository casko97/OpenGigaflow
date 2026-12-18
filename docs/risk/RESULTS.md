# Risk critic (PPO-Lagrangian): results so far

Status: 2026-12-18, branch `risk-ppo-lagrangian`. Fine-tuning results have 3 seeds unless marked; from-scratch
results have 1 seed.

## Summary

- **The critic gets more safety per unit of progress than a larger crash penalty.** At equal goals, crash penalty ×2,
  ×4 and ×8 each have about 0.2 pp more collisions than the critic line, twice the pre-set 0.1 pp margin.
- **Crash penalty ×2 plus a near-miss penalty on the same contact signal ties the critic** (+0.09 pp, inside the
  0.1 pp margin). The critic's added value over the best reward shaping is modest.
- **The two get safer in different ways.** The penalties make the policy cautious all the time: longer following
  gaps and lower speed. The mild critic keeps the control's pace and gap and acts inside conflicts: it is more often
  already braking when a conflict starts, brakes at a higher time to contact, and fewer of its conflicts turn
  critical. It doesn't brake harder.
- **That doesn't show up as fewer crashes.** Against the combined penalty, crashes are equal; the critic has fewer
  close calls (−19% time within 1.5 s of contact) and drives 1.1% further.
- **About 75-85% of the remaining crashes involve a partner that can't see the ego car.** No method removes them;
  the penalties and the mild critic cut them by 6-13%, and only strict critic limits by a third or more (−34%,
  −49%), at a cost of 4-9% in distance.
- **From scratch (one seed), the critic helps learning** (more goals, less off-road) **but its cars are hit from
  behind much more**, mostly by partners that can't see them.

## Setup

**Method.** PPO with a learned safety-cost critic (state value, TCN) and a Lagrange multiplier λ that grows while
the estimated cost is above a fixed limit. The cost is a near-miss score per step:

- *old score*: graded exp(1/TTC) plus proximity;
- *contact score* (`risk.transient_cost=contact`, used from 2026-12-16): time to contact of the two boxes, grown
  by 0.3 m, under constant velocity and constant turn rate. Its mean in training traffic is about 42% of the old
  score's, so limits don't carry over between the two.

**Fine-tuning runs.** All start from the released `opengigaflow_v_1_0_0_seed_1000` weights: 60-epoch critic-only
warm-up, then 2B steps, learning rate 1e-4, latent weight 10, λ from 0.1 at rate 0.05. Seeds 1-3 differ in training
seed, not in starting weights. Run names: `risk_fixed_state_value_pretrained_2b_w10_<limit>_s<seed>`.

| Arm | Run-name part | What changes |
|---|---|---|
| Control | `risk_baseline_pretrained_2b_s*` | same fine-tuning, risk off |
| Critic, old score | `w10_s*` (0.083), `w10_l065`, `w10_l050` | cost limit |
| Critic, contact score | `w10_contact030`, `_contact022`, `_contact016` | cost limit |
| Critic, no crash penalty | `nohazard_..._w10_l065`, `_separate`, `_separate_crash07` | crash penalty out of the reward; separate crash λ |
| Crash penalty | `risk_baseline_pretrained_2b_penalty2/4/8` | crash penalty ×2, ×4, ×8, no critic |
| Near-miss penalty, old score | `..._nearmiss003`, `_nearmiss01` | 0.03/s or 0.1/s per unit of score |
| Combined penalty | `..._penalty2_nearmiss_contact007` | crash penalty ×2 plus 0.07/s of the contact score |

**From-scratch runs** (4B steps, gentle λ start): `risk_fixed_state_value_scratch_contact070_s1` and `_contact035_s1`,
compared with `risk_baseline_long_s1` (risk off) and `risk_fixed_state_value_scratch_gentle_s1` (old score).

**Disturbed eval.** The standard self-play evals have almost no crashes, because they switch off the training
disturbances. All crash results use `selfplay_fast` with 1000 scenarios, `dt` 0.3 s, 400 steps, and the training
disturbances on: 5% blind partners, phantom braking, 30% scripted pedestrians, pose noise.

**Decision rule, fixed before the baseline results.** Compare collisions at equal goals against the critic line:
more than 0.1 pp above it = the critic adds something; within 0.1 pp = tie; more than 0.1 pp below = the simple
reward is better.

## Disturbed eval

![Collisions against goals in the disturbed eval](risk_tradeoff.png)

Means over seeds, sorted by goals:

| Run | Seeds | Goals | Collisions % | At fault % | Pedestrian % | Near misses/km | Distance (m) | Speed (m/s) |
|---|---|---|---|---|---|---|---|---|
| Control | 3 | 7.680 | 1.61 | 0.50 | 0.35 | 7.41 | 864 | 7.21 |
| Critic contact030 | 3 | 7.638 | 1.27 | 0.35 | 0.23 | 7.12 | 861 | 7.18 |
| Critic old score 0.083 | 1 | 7.622 | 1.38 | 0.37 | 0.25 | 7.08 | 863 | 7.20 |
| Near-miss penalty 0.03/s | 1 | 7.601 | 1.38 | 0.38 | 0.27 | 6.96 | 855 | 7.13 |
| Critic, no crash penalty, 0.065 | 3 | 7.600 | 1.34 | 0.37 | 0.28 | 6.51 | 856 | 7.14 |
| Combined ×2 + 0.07/s | 3 | 7.570 | 1.28 | 0.34 | 0.20 | 7.09 | 851 | 7.10 |
| Critic, no crash penalty, separate limits | 1 | 7.550 | 1.24 | 0.27 | 0.18 | 6.49 | 850 | 7.09 |
| Critic old score 0.065 | 3 | 7.529 | 1.12 | 0.29 | 0.17 | 6.41 | 847 | 7.06 |
| Penalty ×2 | 3 | 7.526 | 1.33 | 0.31 | 0.20 | 7.22 | 846 | 7.06 |
| Penalty ×4 | 3 | 7.440 | 1.22 | 0.32 | 0.16 | 7.05 | 839 | 7.00 |
| Critic old score 0.05 | 1 | 7.393 | 0.99 | 0.29 | 0.15 | 5.91 | 834 | 6.95 |
| Critic, no crash penalty, separate, crash λ from 0.7 | 1 | 7.375 | 1.02 | 0.24 | 0.13 | 6.46 | 832 | 6.94 |
| Near-miss penalty 0.1/s | 1 | 7.365 | 1.20 | 0.36 | 0.23 | 5.99 | 828 | 6.91 |
| Critic contact022 | 3 | 7.346 | 0.91 | 0.23 | 0.13 | 6.56 | 829 | 6.91 |
| Penalty ×8 | 3 | 7.275 | 1.08 | 0.25 | 0.09 | 6.89 | 822 | 6.86 |
| Critic contact016 | 3 | 6.972 | 0.66 | 0.16 | 0.07 | 5.86 | 787 | 6.56 |

"Near misses/km" is the simulator's built-in TTC measure, not the contact score; it underestimates the contact
critic's effect on close calls (see below).

**Reading against the decision rule:**

- Crash penalty alone, ×2, ×4, ×8: 0.19-0.22 pp above the critic line at equal goals, in every seed. The critic
  adds something.
- Combined ×2 + 0.07/s: 1.28% against 1.19% on the critic line, +0.09 pp. Tie, at the edge; seed-to-seed spread
  is about 0.1 pp.
- Contact score vs old score: the two critic lines coincide (old 0.065: 1.12% at 7.53 goals; contact line 1.14%
  there). The new score doesn't move the trade-off.

## How the policies drive: replay comparisons

Each policy was recorded on the same 240 disturbed scenarios per seed (720 paired scenarios over 3 seeds) and
compared with the same-seed control. Crash rates are per 1000 cars, with 95% CIs from resampling scenarios.

| vs control | Crashes | At fault | Hit from behind | Pedestrian pop-up | Time < 1.5 s from contact | Gap < 0.5 m moving | Distance | Median gap to car ahead (control 2.62 s) |
|---|---|---|---|---|---|---|---|---|
| Critic contact030 | −15% [−24, −6] | −28% | −12% | −32% | −41% | −67% | −0.5% | 2.68 s |
| Critic contact022 | −42% [−49, −35] | −51% | −32% | −62% | −71% | −88% | −4.2% | 3.07 s |
| Critic contact016 | −56% [−63, −50] | −60% | −52% | −79% | −84% | −96% | −9.0% | 3.55 s |
| Penalty ×2 | −12% [−21, −3] | −15% | −6% | −34% | −9% | −15% | −2.2% | 2.82 s |
| Penalty ×4 | −21% [−29, −12] | −35% | −9% | −45% | −20% | −37% | −2.9% | 2.94 s |
| Combined ×2 + 0.07/s | −21% [−29, −13] | −37% | −19% | −43% | −27% | −51% | −1.5% | 2.89 s |

- **At equal distance, the critic removes more crashes than the crash penalty.** Penalty ×4 gives −21% at −2.9%
  distance; interpolating between contact030 and contact022 gives about −32% there (two points only).
- **Penalties raise the following gap at every strength** (+0.2 to +0.3 s already at ×2) and lower speed. That cuts
  pedestrian pop-ups and at-fault crashes, but hardly changes hits from behind or crashes with blind partners.
- **The mild critic leaves gap and distance almost unchanged** and cuts close calls the most. Stricter limits
  slow down too (gap 3.55 s at 0.016).
- **contact030 vs combined directly:** crashes +7% [−2, +18]; time within 1.5 s of contact −19% (−20, −19, −17 by
  seed); distance +1.1%. The crash-type differences between the two (hits from behind, pedestrian pop-ups) changed
  sign between seeds and are not findings.

## What happens inside conflicts

A **conflict** starts (onset) when a car moving above 1 m/s gets a predicted time to contact below a threshold
(3 s or 2 s; boxes grown by 0.3 m, 1 m for pedestrians), and ends when it goes back above it. Braking means at least
1 m/s² of deceleration; "already braking at onset" counts braking in the 1.5 s before onset. About 270,000-290,000
conflicts per run at 3 s and 110,000-140,000 at 2 s, 3 seeds.

**Critic contact030 vs combined penalty** (difference [95% CI]):

| | 3 s: combined | 3 s: critic | 3 s: difference | 2 s: combined | 2 s: critic | 2 s: difference |
|---|---|---|---|---|---|---|
| Conflicts per km | 9.63 | 9.79 | +0.16 [+0.08, +0.23] | 4.29 | 3.93 | −0.35 [−0.40, −0.30] |
| Speed at onset (median) | 5.29 m/s | 5.31 m/s | +0.02 | 4.81 m/s | 4.78 m/s | −0.03 |
| Already braking at onset | 37.0% | 39.1% | +2.1 pp [+1.8, +2.4] | 44.3% | 48.0% | +3.8 pp [+3.3, +4.2] |
| Braking delay after onset (median) | 0.9 s | 0.6 s | −0.3 s | 0.6 s | 0.6 s | 0 |
| Time to contact when braking starts | 1.90 s | 2.00 s | +0.10 s | 1.39 s | 1.44 s | +0.04 s |
| Hard braking (≥ 3 m/s²) | 1.66% | 1.57% | −0.09 pp | 3.6% | 3.7% | no difference |
| Conflicts reaching < 1.5 s | 21.8% | 18.2% | −3.6 pp [−3.9, −3.3] | 50.1% | 46.2% | −3.9 pp [−4.4, −3.4] |
| Conflicts reaching < 0.5 s | 0.89% | 0.58% | −36% | 1.99% | 1.42% | −29% |
| Pedestrians: reaching < 0.5 s | 3.4% | 1.7% | −1.6 pp | 6.0% | 3.2% | −2.7 pp |
| Conflict ends in crash | 0.15% | 0.16% | no difference | 0.33% | 0.38% | +0.05 pp [+0.01, +0.09] |

Against the control, both approach conflicts about 0.2 m/s slower. Only the critic changes the response: the
combined penalty is braking at onset about as often as the control (−1.0 pp at 3 s, −0.3 pp at 2 s).

- **Before conflicts the two are the same:** same approach speed, similar number of 3 s conflicts.
- **Inside conflicts the critic acts earlier, not harder.** More of its conflicts start while it is already braking,
  so more are resolved before they get to 2 s (8% fewer 2 s conflicts) and fewer reach 0.5 s.
- **Crashes per km from conflicts are the same** for both (about 0.015 at 2 s), matching the crash tie.
- **One exception:** in 2 s conflicts with a vehicle behind, slightly more of the critic's end in a crash
  (1.44% vs 1.16% [+0.03, +0.60 pp]). Braking doesn't help against a car from behind, and earlier braking may
  surprise a partner that can't see the car. Small effect; it matches the from-scratch pattern below.

## From-scratch runs (seed 1)

**Training** (mean of the last 10% of 4B steps):

| Run | Goals per car | Collision | Off-road | Both | λ at end |
|---|---|---|---|---|---|
| Baseline (`risk_baseline_long_s1`) | 0.057 | 9.2% | 17.4% | 26.6% | none |
| Gentle, old score | 0.059 | 10.4% | 13.9% | 24.3% | 0.003 |
| contact070 | 0.076 | 10.7% | 12.0% | 22.7% | 0.028 |
| contact035 | 0.069 | 10.6% | 8.5% | 19.1% | 0.128 |

The contact runs lead in goals from early on (0.040 vs 0.018 at 2B for contact070) and keep it at 4B, unlike the
old-score gentle run. The safety gain is off-road; collisions are about 1.4 pp higher. Training throughput with the
critic is less than half the baseline's (0.34M vs 0.73M steps/s).

**Replays** (240 disturbed scenarios, against `risk_baseline_long_s1`; these policies are weak in this eval, at about
1.5-1.7 goals and 0.25 km per car):

| Run | Crashes | Distance | Hit from behind | Partner can't see the ego car | At fault |
|---|---|---|---|---|---|
| contact070 | +21% [+5, +40] | +16% | 44 → 90 | +72% | +8% |
| contact035 | +28% [+11, +49] | −3% | 44 → 166 | ×3 | −16% |
| Gentle, old score | −1% | +7% | 44 → 116 | +125% | −47% |

The from-scratch critics cause fewer crashes themselves but are hit from behind far more, almost always by partners
that can't see them. contact070's extra crashes come with 16% more distance (per km about equal).

## Caveats

- **Crash types are noisy.** With 240 scenarios and one or two seeds, crash-type differences changed sign: the
  2-seed advantages of the critic over the combined penalty on rear hits and pedestrian pop-ups vanished with a third
  seed, and an earlier rear-hit difference failed to replicate on new scenarios. Totals, close-call time, distance,
  following gap and the conflict measures are stable across seeds.
- **The conflict intervals pool the seeds** and resample scenarios; they don't show seed-to-seed spread.
- **The recordings are at 0.3 s steps,** so braking delays come in 0.3 s units and onset is known to within 0.3 s.
- **The 3 s threshold includes routine approaches** (about half of 3 s conflicts never involve braking); the 2 s
  results are the sharper test, and agree.
- **All seeds fine-tune the same starting weights.**
- **The effects in normal driving are small in absolute terms** (0.2 s of following gap, about 1% distance). The
  close-call and conflict differences are the larger and stronger results.
- **From-scratch results are one seed each.**

## Open questions

1. Do seeds 2-3 of the from-scratch contact runs keep the goals gain and the rear-hit pattern?
2. Crashes with partners that can't see the ego car are the largest remaining failure, and nothing tested
   addresses them.
3. Not run: action-value critic (`risk_fixed_action_value_..._l065`, no disturbed eval yet), PID λ (written, on
   hold), near-miss penalty on the contact score alone (cancelled).

## Data and reproduction

- Disturbed-eval summaries: `experiments/berzelius_evals/<run>/eval/selfplay_fast_*/disturbed_1000/` (copied from
  Berzelius; `experiments/` is not in git). The figure: `python scripts/berzelius/risk_tradeoff.py
  experiments/berzelius_evals <out.png>`.
- Training logs of the from-scratch runs: `experiments/berzelius_logs/`; summary with
  `python scripts/berzelius/risk_summary.py experiments/berzelius_logs/*`.
- Replay recordings, comparisons and conflict analysis: [scripts/risk_analysis/](../../scripts/risk_analysis/README.md).
  The recordings themselves (about 12 GB) are not in the repository.
