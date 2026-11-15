# 01 — Original proposal (summary)

*Misjudge or Misrespond? Why Domain-Randomized Walking Robots Fall* — project proposal,
Advanced Topics in RL, Fall 2026. Himil Vasava, Amogh Dixit, Shivam Mittal.

This is a faithful summary of the proposal as submitted. Agreed changes are in
`02_review_and_revisions.md`; where they conflict, **02 wins**. Keep the original PDF at
`docs/proposal.pdf`.

## 1. Goal

Train legged walking policies in simulation with domain randomization over three properties
the robot cannot sense directly: **ground friction**, **payload mass**, **motor strength**
(delivered vs. expected torque). The policy sees only joint + IMU readings over a short
memory window, so it must infer these from recent steps. Questions:

1. Does the policy build an internal estimate of each property, and at which layer does that
   estimate start driving the action? (found with causal patching)
2. When the robot falls on a value it saw rarely or never, is it **misjudgment** (estimate
   wrong) or **misresponse** (estimate right, action wrong)?
3. Does the answer tell us how to fix the policy — does a diagnosis-guided training change
   beat randomizing over a wider range?

Framed as an algorithm project: the modification is diagnosis-guided DR training; most of
the work is the analysis that chooses it.

## 2. Motivation and novelty

- Claims that policies "learn the terrain" usually rest on t-SNE of a latent (Luo et al.,
  2026, MILD) or a regression from activations to the parameter (OpenAI et al., 2019) — this
  shows information is present, not used.
- RMA and A-RMA (Kumar et al., 2021, 2022) compare teacher vs. student, showing estimation
  error costs performance on average. No work found that diagnoses **individual failures**.
- Why it matters: the two failure kinds need different fixes (better estimation vs. more
  practice responding). Practice today: widen ranges and retrain.
- Non-trivial because: probing ≠ use; whole-layer patching also copies posture/gait phase,
  so patch only the property direction vs. random directions; different conditions can look
  alike; replaying a fall needs full simulator save/restore.

## 3. Approach

### 3.1 Policies (all trained by us, several seeds each)
- **MLP with memory window:** last H observations stacked; H from 1 (no memory) to ~1 s.
- **GRU:** recurrent policy.
- **RMA:** teacher sees true properties → latent z; adaptation module estimates ẑ from
  history. ẑ explicit → ground truth for the diagnosis.

### 3.2 Making useful failures
Per property: **common** region (control), **rare band** (sampled much less), **hole**
(never sampled, neighbours are), **beyond range** (test only). Each member randomizes only
their property. Ranges and bands chosen in pilots so falls are frequent but not universal.

### 3.3 Finding the decisive layer
- **Probing:** per-layer linear regressor activations → true parameter; controls: randomly
  initialized network, shuffled labels.
- **Causal patching:** two episodes differing only in the parameter; at a matched gait
  phase, copy layer l's component along the probe direction from donor to recipient; measure
  gait shift (stride length, foot clearance, base height, step frequency) toward the donor,
  vs. random directions of the same size. Decisive layer = where targeted patch moves gait
  most of the way. Readable-but-no-effect layers carry information without using it.

### 3.4 Diagnosing each fall (original version — revised in 02)
1. Save state shortly before the fall; read estimate with the probe.
2. Replay with same seed, patching a correct estimate into the decisive layer — taken from a
   successful episode at the nearest well-trained value; beyond range, the most extreme
   learned estimate.
3. No fall → misjudgment; still falls → misresponse; survives longer → record time gained.
For RMA: replace ẑ with teacher z for the true parameters → ground-truth label, used to
validate the patching diagnosis before trusting it on MLP/GRU.

### 3.5 Diagnosis-guided fix (original version — revised in 02)
Decisive layer splits the network into sensing (≤ layer) and acting (> layer).
- **Sensing-side (misjudgment):** auxiliary loss predicting the true property; longer memory
  window; oversample conditions where the probe estimate was most wrong.
- **Skill-side (misresponse):** freeze sensing part; fine-tune acting part on conditions where
  estimate was right but robot fell.
Baselines at equal env steps: uniform DR over same range; uniform DR over wider range.

## 4. Evaluation

**Metrics:** fall rate, time to fall, velocity-tracking error; probe R² per layer; patching
effect (gait change as fraction of gap, vs. random directions); share of falls labeled
misjudgment/misresponse by architecture × window × region; agreement with RMA ground truth.
Averaged over seeds with CIs (Patterson et al., 2023).

**Hypotheses:**
- **H1** (estimate exists): for at least friction, some layer reaches probe R² ≥ τ_probe,
  clearly above both controls.
- **H2** (decisive layer): targeted patch at one layer moves gait ≥ 50% toward donor; random
  directions < 10%.
- **H3** (split is predictable): misjudgment share drops as memory window grows, and is higher
  in rare band and hole than beyond range.
- **Diagnosis check:** on RMA, patching diagnosis agrees with ẑ→z swap on ≥ τ_agree of falls.
- **H4** (fix works): at equal budget, diagnosis-guided fix lowers fall rate on rare, hole,
  beyond values more than both baselines, non-overlapping CIs.

**Ablations:** architecture; memory vs. none; targeted vs. whole-layer patching.
**Sensitivity:** window length; rare-band and hole width; how far before the fall replay starts.

## 5. Code base (original)
Isaac Lab / MuJoCo Playground / legged_gym; framework PPO (rsl_rl or Brax PPO); add motor
strength DR, rare/hole samplers, history stacking, save/restore; own RMA, hooks, sklearn
probes. → **Now: MuJoCo Playground + Brax PPO + JAX interventions** (see 04).

## 6. MDP
- **Robot:** a simulator-provided legged robot → **now Unitree Go1**.
- **State:** base pose, orientation, linear/angular velocity, joint pos/vel, foot contacts,
  velocity command, hidden params (μ, Δm, k). Partially observable.
- **Observations:** IMU angular velocity + orientation, joint pos/vel, command, previous
  action; stacked over H or fed to GRU. **No base linear velocity, no height map.** Only the
  RMA teacher sees (μ, Δm, k).
- **Actions:** target joint angles as offsets from standing pose → PD controller → torques.
- **Reward:** framework's standard velocity-tracking reward, unchanged.
- **Discount:** γ = 0.99 (see open question on Playground's default).
- **Episodes:** fixed time limit; early termination when base touches ground = fall.

## 7. Team
Each member owns one property and runs the full pipeline for it across architectures, and
builds one piece of shared code. Shared: env setup, cross-property comparison, write-up.
(Property ownership not yet assigned — see 06.)

## 8. Future work
Decisive-layer movement during fine-tuning (A-RMA stage 3); visual sim-to-real gap.

## References (from proposal)
Kumar et al. RMA, RSS 2021 · Kumar et al. A-RMA, IROS 2022 · Luo et al. MILD,
arXiv:2608.19955, 2026 (**verify ID**) · Mittal et al. Orbit, RA-L 2023 · OpenAI et al.
Rubik's Cube, arXiv:1910.07113 · Patterson et al. Empirical design in RL, arXiv:2304.01315 ·
Rudin et al. legged_gym, CoRL 2022 · Zakka et al. MuJoCo Playground, arXiv:2502.08844.
**To add:** Makelov et al. (ICLR 2024) subspace-patching illusion; Zhang & Nanda (ICLR 2024)
activation-patching best practices; optionally Hybrid Internal Model (arXiv:2312.11460).
