# Driver behaviour and realism analysis: analysis and plan

Status: proposal, 2026-12-18. Nothing here is implemented as a package yet; first versions of the conflict and
replay measures exist in `scripts/risk_analysis/`.

This proposes a new analysis repository (working name `driver-behaviour-analysis`) with two parts:

- **Part 1, behaviour statistics:** interpretable traffic-engineering measures (gaps, headways, conflicts,
  yielding) for self-play policies and for humans in recorded datasets.
- **Part 2, WOSAC realism:** the Waymo Open Sim Agents Challenge metrics, so the same policies also get the
  standard distributional realism score.

The two parts share the data layer: one trajectory table that every source is converted to. The simulators keep
only what must run inside them (recording and rollout export); all analysis lives in the new repo, so it can serve
OpenGigaflow and self_play_cpp alike.

## Goal

Realism scores such as WOSAC compare trajectory distributions. They say little about the behaviours traffic
engineers use to judge drivers: how large a gap a driver accepts, how closely it follows, how late it yields.
A model can do well on error metrics and still leave gaps no human would leave (the "Beyond RMSE" point).

We want a repeatable measurement, not one-off scripts:

1. A fixed battery of interpretable behaviour statistics, computed the same way for simulated and human drivers.
2. Human reference ranges from naturalistic data (inD, exiD, highD; nuPlan and WOMD as secondary sources, since a
   validation study found WOMD may understate the variability and risk of naturalistic driving).
3. The WOSAC realism score for the same policies, so results connect to the established benchmark, and so we can
   show where the two kinds of measure disagree.
4. A report that places each policy inside or outside the human range, per statistic and per situation, next to its
   realism score, and shows which training choices move it.

## What we have today

The risk-critic work already used this kind of analysis, as scratch code (not in any repo):

| Piece | Where | Limits |
|---|---|---|
| Recording of rollouts | `opengigaflow eval ... eval.render_scenarios=true eval.keep_zlib_replays=true` writes `.replay.zlib` per scenario | the disturbed eval ran at `env.dt=0.3`, too coarse for PET and TTC |
| Per-step agent state in a replay | `agent_f32`: x, y, z, heading, length, width, speed, steer, long./lat. acceleration, long./lat. jerk; `agent_i32`: id, type, active, current lane index, partner-blindness and phantom-braking flags; `metrics_f32`: collision, at-fault, TTC, ...; `traffic_i16`: light states | no route; map topology only in the `.bin`, not in the replay header |
| Map topology | `.bin` road elements have entries/exits; traffic controls have `junction_id` and types incl. yield and stop signs | no explicit conflict zones between junction lanes |
| Human driving in the simulator | `nuplan_multi/single`, `womd_multi/single` benchmarks replay logs (`simulation_mode: replay`), with the logged trajectory as a ghost | data present here: one nuPlan scenario; WOMD and nuPlan sets must be fetched; short horizons (WOMD 9.1 s) |
| Behaviour analysis | `scripts/risk_analysis/`: `compare.py` (crash types, contact-time near misses, time gap to the car ahead, speed near pedestrians) and `conflicts.py` (conflict response, below) | working analysis code, no tests, no human data, CARLA towns only, replays at 0.3 s steps |
| WOSAC metrics | PufferDrive `pufferlib/ocean/benchmark/` (local checkout at `~/phd-code/PufferDrive`): a PyTorch port of Waymo's metrics with tests, the 2024 challenge configuration, and an importer for rollouts saved as `.pkl` | not connected to OpenGigaflow; OpenGigaflow evaluation is deterministic, so it cannot yet produce 32 different rollouts per scene |

The self-play benchmarks run on the 8 CARLA towns, which have no human traffic. So today we can compare policies
with each other, but not with humans.

## Shared data layer: one trajectory table

Convert every source to one table, resampled to a common rate (10 Hz, the rate of WOMD and of most drone-data
analyses), and run everything in both parts only on that table:

`source, scenario_id, rollout_idx, agent_id, agent_type, t_seconds, x_m, y_m, z_m, heading_rad, speed_mps,
accel_mps2, length_m, width_m, lane_idx, flags`

plus, per scenario, the map context the metrics need (lane centrelines, road edges, traffic-light states).

Readers:

- **Simulator replays** (`.replay.zlib`) of self-play policy rollouts. Record at the native `dt=0.0667` and
  without disturbances for the human comparison; the disturbed eval stays a separate robustness study.
- **Simulator logs**: the logged trajectories stored in nuPlan and WOMD `.bin` scenarios.
- **levelXdata CSVs** (highD, inD, exiD): read the tracks directly. The human side needs no simulation.

Both sides go through the same smoothing filter (drone tracks are noisy; simulator states are not), the same
resampling and the same validity masks, so the differences we see come from the drivers, not from the pipeline.

## Part 1: behaviour statistics

### The statistics

Each one is computed per *interaction episode* (a pair of agents in a defined situation), not per frame, so that
long, easy stretches don't drown the critical moments.

| Statistic | Situation | Definition (to fix in code and tests) | Needs a map? |
|---|---|---|---|
| Time headway (THW), distance headway | car following | follower and leader in the same lane, same direction, follower moving > 1 m/s, episode >= 3 s; bumper-to-bumper gap / follower speed | lane only |
| Standstill gap, start-up delay | queues | gap when both stopped; delay from leader starting to follower starting | lane only |
| Time-to-collision (TTC), TET, TIT | any pair | oriented boxes, constant velocity; min per episode, time exposed below 1.5 s / 3 s and the time-integrated deficit | no |
| Deceleration rate to avoid crash (DRAC), maximum required deceleration (MRD) | following, crossing | deceleration needed to stop before the conflict point or match the leader's speed; maximum per episode | no |
| Conflict response | any pair whose time to contact drops below a threshold | braking before onset, braking delay, time to contact at braking, escalation, hard braking, crash outcome; see below | no |
| Post-encroachment time (PET) | crossing and merging paths | time between the first agent leaving the shared area and the second entering it | no, if the area comes from the swept footprints |
| Gap acceptance and critical gap | unprotected left turns, yield/stop entries, merges | for each minor-stream decision, the offered gaps/lags at the conflict point and whether they were taken; logistic fit, critical gap = 50 % point (maximum likelihood, bootstrap CI over episodes) | yes: conflict point and priority |
| Merge behaviour | on-ramps (exiD; CARLA Town04/06) | merge position along the acceleration lane, accepted lead and lag gaps, speed difference to the target lane | yes |
| Yielding timing | conflicts with priority vehicles and pedestrians | when the yielding agent starts braking relative to the other's arrival; who goes first; minimum distance | yes, for priority |
| Speed and comfort | free driving, curves | speed relative to the limit; longitudinal and lateral acceleration and jerk percentiles | lane and speed limit |

### Conflict response: the first statistic we have

TTC and DRAC summarise how close a conflict got; they don't say how the driver responded. The conflict-response
statistic does, and a first version already exists (`scripts/risk_analysis/conflicts.py`, used for the risk-critic
results in [docs/risk/RESULTS.md](../risk/RESULTS.md)).

**Method.**

- **Time to contact** per car and step: the time until its box touches another road user's box, both moving at
  constant speed and turn rate, boxes grown by 0.3 m (pedestrians too). The partner with the smallest time is
  the conflict partner.
- **Conflict:** starts (onset) at the first step where a car moving above 1 m/s gets a time to contact below a
  threshold, after at least one step above it; ends when it goes back above. Two thresholds, 3 s and 2 s: the 3 s
  one also catches routine approaches (about half never involve braking), the 2 s one only sharper conflicts.
- **Per conflict:** braking (deceleration of at least 1 m/s²) already in the 1.5 s before onset; delay from onset to
  braking; time to contact when braking starts; deceleration in the first second; hard braking (at least 3 m/s²);
  minimum time to contact; whether it reaches 1.5 s and 0.5 s (escalation); whether it ends in a crash; speed at
  onset.
- **Split by partner:** vehicle ahead, vehicle behind, vehicle to the side, pedestrian. Braking only helps when
  the partner is ahead.
- **Comparison:** paired scenarios, 95% intervals from resampling scenarios.

**What it showed.** Two policies with the same crash rate and the same approach speed differed only here: one was
more often already braking when a conflict started (48% vs 44% at 2 s), braked at a higher time to contact, and
had fewer conflicts escalating below 0.5 s (−29%), without braking harder. The aggregate replay measures below
showed that the two differed (less time near contact, shorter following gap for the critic), but not how. This is
the kind of behaviour statistic the project is about.

**What it needs to become part of the battery:**

- recordings at the native time step: at 0.3 s steps, braking delays come in 0.3 s units and the delay differences
  between policies disappeared at the 2 s threshold;
- a reaction measure that doesn't depend on a deceleration threshold (for example the time of the jerk peak);
- the same computation on human tracks, after the same smoothing, so the human range can be given; for drone
  data the box margins and braking threshold must be checked against tracking noise;
- unit tests with hand-built conflicts (known onset, known braking time).

### Replay measures used so far

The paired replay comparisons for the risk critic (`scripts/risk_analysis/compare.py`) use three more groups of
measures. They were defined for that study, not validated, and are the starting point for the battery.

**Common rules.** Each car is analysed from the third recorded step until its first infraction (collision,
off-road, red light, stop sign). Cars that are themselves disturbed (blind or phantom-braking at any time) are left
out. Rates are per 1000 analysed cars, or per analysed step for time shares. Two runs are compared on the same
scenarios; 95% intervals come from 1000 resamples of the scenarios. Recordings are at 0.3 s steps.

**Crash classification.** For each crash of an analysed car:

| Field | Definition |
|---|---|
| Partner | the road user at the same height (within 1.7 m) with the smallest box gap at the crash step |
| Type | from the step before the crash, with `f` = direction to the partner along the car's heading and `h` = cosine between the two headings: pedestrian *pop-up* if the pedestrian existed for at most 3 s before the crash, else *pedestrian, seen early*; then *hit from behind* (`f` < −0.7), *head-on* (`h` < −0.7), *same direction, partner ahead* (`h` > 0.7 and `f` > 0.7), *same direction, side* (`h` > 0.7), else *crossing* |
| At fault | the simulator's at-fault flag for that crash |
| Partner blind / phantom-braking | the partner had that disturbance at any step in the 3 s before the crash |
| Undisturbed vehicle | a vehicle partner with neither disturbance |
| Own speed | the car's speed at the step before the crash, in bands below 1, 1-5 and at least 5 m/s |

**Close calls** (share of analysed steps):

| Measure | Definition |
|---|---|
| Time < 1.5 s from contact | time to contact (boxes grown by 0.3 m, constant speed and turn rate) below 1.5 s |
| Within 0.6 m | the same with boxes grown by 0.6 m |
| Gap < 0.5 m while moving | actual box gap to the nearest road user below 0.5 m while the car moves above 1 m/s |
| Old TTC < 1.5 s | the earlier score's TTC: closest-corner distance over closing speed along the line between centres, ignoring partners directly behind or heading the other way |
| Old flagged but clear | old TTC below 1.5 s while the 0.6 m contact time stays at 3 s or more: what the old measure flags that passes clear |
| Mean old / contact score | the two near-miss scores used as training costs, averaged per step |

**Driving style:**

| Measure | Definition |
|---|---|
| Time gap to the car ahead | sampled every 0.9 s while the car moves above 3 m/s: bumper gap to the nearest vehicle ahead in the same direction (heading cosine above 0.9, within 1.5 m laterally, gap below 40 m), divided by own speed |
| Speed near pedestrians | own speed at steps with a pedestrian 0-25 m ahead and within 6 m laterally |
| Speed | own speed at every analysed step |
| Distance per car | speed times 0.3 s, summed over the analysed steps |

**What they showed and where they fall short.** Total crashes, close-call time, distance and following gap were
stable across seeds and separated the methods. Crash types were not: with 240 scenarios and one or two seeds, their
differences changed sign between seeds and on new scenarios, so the battery should report them with seed-level
spread and enough scenarios. The thresholds (3 s window for blindness, 0.7 for the type angles, 40 m for following)
are first choices and need the same tests and human comparison as the conflict statistic.

The statistics from headway to PET need no map annotation and can be built first. Gap acceptance, merges and yielding need
**conflict points and priority**, which is the main new modelling work:

- in the simulator: intersect the centrelines of junction lanes that share a `junction_id` (or whose polylines
  cross), and take priority from yield/stop signs and light states;
- in inD and exiD: from their maps (lanelet2, and OpenDRIVE where provided), or from the trajectories, taking the
  conflict point as the crossing of the two paths and inferring priority from the road layout.

### Comparing with humans fairly

The mix of situations differs between sources (CARLA towns vs German intersections and motorways), so raw
histograms would mostly measure the maps. Three levels, from cheapest to strongest:

1. **Conditioned distributions.** Compare a statistic only within the same situation bin (for example THW at
   follower speed 10-15 m/s; gaps at crossing angles 60-120 degrees). Works with today's CARLA rollouts; the human
   side comes straight from the CSVs.
2. **Log-replay matching.** Run the policy in human-log scenes (`nuplan_multi`, `womd_multi`, later inD/exiD)
   and compare each statistic with what the human did in the same scene. Strongest matching, but short horizons
   give few gap-acceptance decisions per scene. The WOMD scenes are the same ones Part 2 uses.
3. **Self-play on human-data maps.** Convert inD intersections and exiD ramps to `.bin`, seed with logged
   initial states and routes, and let the policy drive the whole scene. Matches the geometry and demand, keeps
   long horizons, and gives many gap decisions.

**Human range:** per statistic and situation bin, the human 5-95 % band, and the spread between human datasets
(highD vs exiD for THW, for example) as a noise floor: a policy difference smaller than the human-to-human
difference is not a finding.

**Where a policy sits:** the share of its episodes outside the human 1-99 % range, its median as a human
percentile, and the Wasserstein-1 distance to the human distribution, each with a bootstrap CI over scenarios.

## Part 2: WOSAC realism measures

### What WOSAC measures

For each WOMD scene, the simulator starts from 1.1 s of logged history and produces 32 rollouts of 8 s at 10 Hz.
For each agent and each feature, the 32 rollouts form a distribution (a histogram, or a Bernoulli rate for the
event features), and the score is the likelihood of what the human actually did under it. The per-feature
likelihoods are combined with fixed weights into the realism meta-metric:

| Group | Features |
|---|---|
| Kinematic | linear speed, linear acceleration, angular speed, angular acceleration |
| Interactive | distance to the nearest object, collision, time to collision |
| Map-based | distance to the road edge, off-road; traffic-light violation in the 2025 configuration (weight 0 in 2024) |

minADE is reported next to it but is not part of the meta-metric.

### How it fits in the repo

- **Metrics:** bring in PufferDrive's PyTorch port (features, estimators, the challenge configurations and its
  tests) rather than writing a new one. It runs on GPU and is much faster than Waymo's TensorFlow version, and
  PufferDrive publishes baselines computed with it (a self-play agent, SMART-tiny-CLSFT, the logs as upper bound).
- **Input:** the trajectory table with `rollout_idx` 0-31, plus each scene's road edges and light states. The
  logged WOMD tracks are the reference, read by the same WOMD reader as in Part 1.
- **Parity check:** before trusting it, score the same rollouts with Waymo's official implementation and with
  the port on a sample of scenes, and require agreement within a stated tolerance. Scoring the logs themselves
  should reproduce the port's published upper bound (0.8179 on its 229 clean validation scenes).

### What OpenGigaflow needs to produce rollouts

| Need | Today | Change (in OpenGigaflow) |
|---|---|---|
| 32 different rollouts per scene | evaluation runs deterministic inference | an option to sample actions (and a per-rollout seed) in the `womd_*` benchmarks |
| Start after 1.1 s of history, 8 s horizon | `womd_multi`: 91 steps at `dt=0.1` from the log start | start control at step 10 and run 80 steps |
| The WOSAC agents | policy controls vehicles; the rest is replayed from the log | pedestrians and cyclists replayed from the log would score as perfectly human, so score vehicles only, or mark the numbers as such |
| Export | `.replay.zlib` per scenario | write the 32 rollouts per scene into the trajectory table (or PufferDrive's `.pkl` layout: `x, y, z, heading, id` per agent and rollout, 81 steps) |
| WOMD scenes | `opengigaflow/resources/wod-motion_val` is referenced but not present here | fetch the validation set; check that PufferDrive's WOMD `.bin` files (including its 229 clean scenes) load in OpenGigaflow, or convert |

Our policies are goal-conditioned, and the goal comes from the end of the log, so they see where the human ended
up. PufferDrive makes the same choice and says so; our numbers must say it too, and they are not comparable with
leaderboard entries that infer intent.

### Reading the two parts together

WOSAC answers "does the policy's motion look like the logs over 8 s?"; Part 1 answers "does it make the
decisions human drivers make, at human margins?". The project's claim is that these can disagree. So the report
shows, per policy, the meta-metric next to the behaviour statistics, and the WOMD scenes are scored by both.

## Training choices to study

We already have suitable runs, all from the same pretrained policy: control, risk critics at several limits (old
and contact score), crash and near-miss penalty baselines, critic without crash penalty, and the from-scratch
runs. That makes "rule constraints and quality rewards" a study we can start without training. Human anchors (for
example a behaviour-cloning term or a log-replay reward) would be new training work, after the measurement exists.

## Checks that the measurement works

- Unit tests with hand-built trajectories whose answers are known (a follower at exactly 1.5 s THW, two cars
  crossing with a 2.0 s PET, a gap series with a known critical gap).
- The same human dataset read twice at different rates must give the same statistics within tolerance.
- WOSAC: parity of the port with Waymo's implementation, and the logs' own score reproduced (above).

## What we need to implement

### In the new analysis repo

| # | Work | Output | Size (rough) | Depends on |
|---|---|---|---|---|
| 1 | Repo skeleton (package, tests, CI, formatting) and the trajectory table with its simulator-replay reader | `driver-behaviour-analysis` repo | 3-4 days | none |
| 2 | Map-free statistics: THW, DHW, standstill gap, start-up delay, TTC/TET/TIT, DRAC/MRD, conflict response (starting from `scripts/risk_analysis/conflicts.py`), path-based PET, speed and comfort; episode extraction | statistics module with unit tests | 1 week | 1 |
| 3 | Human data readers: highD, inD, exiD CSVs; nuPlan/WOMD log trajectories and map context from `.bin` | readers, cached tables | 3-4 days, plus data access | 1; data licences |
| 4 | Conflict points and priority: from `.bin` lanes/junctions/signs in the simulator, from maps or paths in inD/exiD | conflict-zone module with tests on a CARLA junction | 1-1.5 weeks | 1, 3 |
| 5 | Gap acceptance, merges, yielding: decision-episode extraction, logistic critical-gap fit with bootstrap | statistics module with tests | 1 week | 4 |
| 6 | WOSAC metrics: bring in PufferDrive's port and tests, adapt its input to the trajectory table, parity check against Waymo's implementation | `realism` module | 4-5 days | 1, 3 (WOMD) |
| 7 | Report: human bands per situation, policy placement and distances, WOSAC scores, figures and an HTML page per policy set | report command | 4-5 days | 2, 3, 6 (5 for full) |

### In OpenGigaflow

| # | Work | Size (rough) | Depends on |
|---|---|---|---|
| 8 | Recording preset for behaviour analysis: native `dt`, no disturbances, zlib kept | 1 day | none |
| 9 | WOSAC rollouts in the `womd_*` benchmarks: sampled actions with per-rollout seeds, start at step 10, 80 steps, export of 32 rollouts per scene | 3-4 days | WOMD data |
| 10 | Log-replay matching on nuPlan/WOMD for Part 1 (paired per-scene comparison) | 2-3 days | 2, 9 |
| 11 | inD/exiD map conversion to `.bin` (via OpenDRIVE where provided, else lanelet2) and self-play seeded from logs | 2-3 weeks, the riskiest item | 3, 4 |

Items 1, 2, 3, 7 and 8 give a first result on car following, TTC, DRAC and PET for the existing runs against
highD and inD, in about 3 weeks. Items 6 and 9 add the WOSAC score (about 1.5 weeks more), items 4-5 gap acceptance
and yielding, and item 11 the strongest matching.

The new repo adopts this repo's coding rules: external data (CSVs, maps, replays, rollout files) validated on
load with explicit errors, named constants with units for every threshold, deterministic episode order and
bootstrap seeds.

## Open decisions

1. **Human datasets.** highD, inD and exiD need a non-commercial research licence from levelXdata; the request
   takes some days. Is that fine, and do we also fetch nuPlan and WOMD validation sets?
2. **First situations.** Proposed: car following (highD), unsignalised intersections (inD), on-ramp merges (exiD).
   Roundabouts (rounD) could follow.
3. **Matching level for the first paper.** Conditioned distributions plus log replay may be enough; self-play on
   converted inD/exiD maps is the strongest but the largest single piece of work.
4. **Pedestrians.** The simulator's pedestrians are scripted, so yielding to pedestrians measures the policy
   against scripted walkers. Include it, or limit yielding to vehicle-vehicle conflicts?
5. **WOSAC configuration.** The 2024 weights (what PufferDrive's port uses) or the 2025 ones with traffic-light
   violation? Proposed: 2025 as the headline, 2024 for comparison with PufferDrive's baselines.
6. **WOSAC code licence.** PufferDrive's repository is MIT-licensed, but these files say they are adapted from
   Waymo's `wdl_limited` code, which is released under Waymo's own non-commercial licence. Check what that allows
   before copying the port into a repo we publish.
