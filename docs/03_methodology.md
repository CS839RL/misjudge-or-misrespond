# 03 — Methodology (implementation level, revised)

This is the method as we will build it, with all revisions from `02` folded in. Numbers marked
*(pilot)* are placeholders to be set from pilot runs; record the chosen values here.

Notation: θ ∈ {μ, Δm, k} is the randomized property for a given policy; the other two are
nominal. h_l(t) = activation of layer l at control step t.

---

## 1. Property distributions

For each property, a 1-D sampler over the training range with four regions:

| Region | Train density | Purpose |
|---|---|---|
| common | high (uniform over most of range) | control |
| rare band | ρ_rare × common density *(pilot; e.g. 0.05–0.1)* | under-sampled |
| hole | 0 (values on both sides are sampled) | never seen |
| beyond | — (test only) | extrapolation |

Example for friction *(pilot)*: train μ ∈ [0.2, 1.2], hole [0.45, 0.55], rare band chosen on the
other side of the range (e.g. [0.9, 1.0]) or adjacent — decide in pilot; beyond: μ < 0.2.
**Friction pilot v3 (2026-11-22, `configs/m3_friction_*.json`, 06 Q3):** train [0.14, 0.8], rare band
[0.14, 0.18] (ρ = 0.05), hole [0.22, 0.4]; beyond = μ < 0.14 (and 1.0 as a check). v2 (train [0.2, 0.8],
rare [0.2, 0.25], hole [0.32, 0.4]) gave no excess hole falls (1%, same as common) and a weak rare band
(3.6%); v3 puts the rare band where the fall rate rises fastest and widens the hole.
Goal: falls in rare/hole/beyond frequent enough to study (tens–hundreds per policy) but not
universal.

Implementation notes:
- **Verified (M0):** the stock DR function `randomize(mjx_model, rng_batch) -> (model_v, in_axes)`
  is called **once per env when the training wrapper is built**
  (`BraxDomainRandomizationVmapWrapper.__init__`); auto-reset does *not* re-sample.
- **Implemented (M1, default pending team confirmation of `06` Q18):** `drdiag.envs.samplers.RegionSampler`
  (piecewise-uniform, exact sampling) + `drdiag.envs.friction`, which **resamples μ every episode**.
  μ is stored in `state.info["friction_mu"]` (its key in `"friction_rng"`); `FrictionVmapWrapper`
  builds each env's model with the floor friction set from the state, and `ResampleOnDone` draws a
  new μ wherever an episode ended. A saved `State` therefore carries its own μ. Use
  `friction.wrap_for_training` as ppo.train's `wrap_env_fn`; `FrictionVmapWrapper.reset_at` resets at
  given μ values (evaluation grids). Config: `"domain_randomization": {"type": "friction_regions", …}`.
- **Verified (M1): Playground's auto-reset** (`full_reset=False`, the default) restarts an env from
  its **cached first state** and **does not reset `info`**. So the initial pose is fixed per env for
  the whole run, and per-episode resampling must sit above the auto-reset (where the final `done`,
  time limit included, is visible). Tests: `tests/test_friction_dr.py`.
- The stock Go1 DR also randomizes masses, CoM, joint offsets, joint friction and armature; the
  friction DR **replaces** it entirely (everything else nominal; sensor noise is env config and stays
  on — default pending team confirmation of `06` Q7).
- Log the sampled θ per episode; evaluation runs use fixed θ grids, not the sampler.
- **Friction:** MuJoCo combines two geoms' friction by **max** unless `priority` differs. The stock
  scene's floor has `priority="1"` (feet 0), so the floor's `geom_friction[floor, 0]` is the
  effective sliding μ (stock DR randomizes exactly that). Keep the priority; verify slip vs. μ.
- **Payload Δm — implemented** (`drdiag.envs.property_dr`, spec `Payload`): Δm kg added at the
  trunk's CoM, spread like the trunk: trunk `body_mass` = 5.204 + Δm, trunk `body_inertia` ×
  (5.204 + Δm) / 5.204, CoM unchanged, `body_subtreemass` of trunk and world kept consistent.
  `body_invweight0` (constraint softness only) stays nominal, as in Playground's mass DR (`06` Q21).
  Same per-episode mechanics as friction: Δm in `state.info["payload_kg"]` (key in `"payload_rng"`),
  `PropertyVmapWrapper.reset_at` for fixed-value grids, `property_dr.wrap_for_training` (or
  `wrap_for_training_from_config`) as ppo.train's `wrap_env_fn`. Config:
  `"domain_randomization": {"type": "payload_regions", …}` (`configs/payload_h15.json`).
  **Verified (CPU):** standing ground reaction = (12.743 kg + Δm)·g to < 0.5% for Δm ≤ 4 kg
  (`tests/test_payload_dr.py`). Example ranges *(pilot)*: train Δm ∈ [0, 5] kg, hole [2, 3],
  rare band [3.5, 4.5]; beyond: Δm > 5 — **superseded 2026-11-19** by the calibration in `06` Q22:
  pilot ranges train [0, 15] kg, hole [9, 11], rare band [12, 13.5] (ρ = 0.05), beyond 15–20 kg,
  evaluated with training-style random commands.
- **Motor strength k:** "torque delivered vs. expected". **Verified (M0):** the Go1 actuators are
  MuJoCo `position` servos: `gainprm[0] = Kp = 35`, `biasprm = (0, −Kp, 0)` — i.e. **no actuator-side
  Kd**; the env's `Kd = 0.5` is passive **joint damping** (`dof_damping`). Torque limits
  (`forcerange`) are ±23.7 N·m (abduction, hip) and ±35.55 N·m (knee). So "scale kp and kd" would
  scale passive damping too, which is not motor strength. Implementation is `06` Q6.
  **Implemented (2026-11-22)** (`drdiag.envs.property_dr`, spec `MotorStrength`): one k for all 12
  motors; `gainprm[0]`, `biasprm[1:3]` and `forcerange` × k, so below the limit the delivered torque is
  k × nominal and the limit itself is k × nominal; `dof_damping` (the env's Kd) stays nominal. k = 1 is
  the nominal model. Same per-episode mechanics as payload: k in `state.info["motor_k"]` (key in
  `"motor_rng"`). Config: `"domain_randomization": {"type": "motor_regions", …}`
  (`configs/motor_h1.json`, `configs/motor_h15.json`). **Verified (CPU):** MJX's `actuator_force` is
  exactly k × nominal below the limit and k × the limit at saturation, for k = 0.3 / 0.6 / 1.2
  (`tests/test_motor_dr.py`). **Ranges v1 (2026-11-25, `06` Q6):** train [0.45, 1.1], rare band
  [0.45, 0.5] (ρ_rare 0.05), hole [0.6, 0.7]; beyond = 0.3–0.425 (weaker) and 1.2 (stronger than nominal).

## 2. Policies

All policies expose `forward(obs_or_hist, carry=None, intervention=None) -> (action_mean, aux)`,
where `aux` contains every hidden activation and `intervention` specifies (layer, function h→h').
With `intervention=None` the output must be bit-identical to the plain network (tested).

- **MLP-H:** input = last H observations stacked. H ∈ {1, 5, 15, 25, 50} at 50 Hz control
  (ctrl_dt = 0.02 s, sim_dt = 0.004 s — verified) → up to 1 s. Hidden [512, 256, 128] (the stock
  Go1 Brax config) *(revisit if layers are too few to be interesting — see 02 R5)*. Brax's defaults
  are **swish** activations and a **tanh-normal** action distribution (deterministic action =
  tanh(mean)); keep or switch to ELU is `06` Q20. The env's `history_len` config field is unused —
  stacking is our wrapper.
- **GRU:** obs → (optional MLP) → GRU(hidden 256) → MLP head. "Layers" for probing/patching =
  pre-GRU MLP output, GRU hidden state, head layers. Training stack is an open question (06).
- **RMA:**
  - Stage 1: base policy π(x_t, a_{t-1}, z_t), z = e(θ) with encoder e (MLP → 8-D). Trained with
    PPO, sees true θ.
  - Stage 2: adaptation module φ(history of last ~50 (x, a)) → ẑ, regression to z on policy's
    own rollouts (on-policy, DAgger-style as in RMA); base policy frozen.
  - Ground-truth diagnosis: replace ẑ with e(θ_true) every step.
- PPO hyperparameters: start from Playground's Go1 joystick defaults; record any change.
- Asymmetric actor–critic is fine (critic may see privileged state); **actor** obs must match the
  proposal's spec (no base linear velocity, no height map). **Verified (M0):** the stock actor obs
  (`state`, 48-d) = local linvel (3) | gyro (3) | gravity (3) | joint pos − default (12) | joint vel
  (12) | last action (12) | command (3). **Drop the linvel** → 45-d per step. There is **no
  gait-phase clock**; phase for matching must come from foot contacts (`06` Q19). The "last action"
  entry lags one step (obs after step t holds a_{t−1}, because the env builds the obs before
  updating `last_act`). The critic's `privileged_state` (123-d) may keep everything.
- **Implemented (M1):** `drdiag.envs.go1.ActorObsWrapper` drops the linvel and stacks the last H
  frames, oldest first (H·45 values); at reset every slot holds the first frame. The history lives
  in `obs["state"]` itself, not `info`, because the auto-reset restores the cached first obs but
  keeps `info` — so history never leaks across episodes (tested). Config: `"obs": {"strip_linvel":
  true, "history_len": H}`. `drdiag.envs.go1.make_env` builds the env for training, eval and replay
  alike; without `obs`/`fall` config sections it is bit-identical to the stock env (tested).
- **Implemented (M2):** `drdiag.policies.mlp_history`. Layers named `input` (normalised obs), `h0`..`hK`
  (post-nonlinearity) and `logits` (tanh-normal loc + pre-softplus scale). `forward(networks, params,
  obs, intervention)` → (deterministic action, activations); `make_inference_fn` gives Brax-style
  policies `policy(obs, key, intervention=None)` that also return activations. Same parameter tree and
  ops as Brax's MLP, so with no intervention init / outputs / gradients / actions are bit-identical to
  Brax (tested) and pre-M2 runs load unchanged. Interventions (`drdiag.policies.interventions`) are
  pytrees (layer + function static, arrays as args, optional per-step time axis): `replace` (whole
  layer / no-op test), `set_along` (Variant A), `swap_component` (§5 targeted patch, Variant B).
  Swish + tanh-normal kept (06 Q20 default).

## 3. Evaluation rollouts and falls

- Fixed θ grid per region; N episodes per θ *(pilot)*; deterministic mean action; fixed seeds for
  command resampling and pushes (store them).
- **Fall** = base (trunk) contact with ground (one definition everywhere). **Verified (M0):** the
  stock flat scene is "feetonly" (trunk geoms have `contype = conaffinity = 0`) and stock
  termination is upside-down only, so trunk contact can't currently happen or be detected. Choose
  between the full-collision scene and a trunk height/tilt rule (`06` Q17).
- **Implemented (M1, default pending team confirmation of Q17):** fall = trunk height < h_min **or**
  tilt > θ_max (or upside down), on the feet-only scene, via `Go1Joystick._get_termination`, so the
  env's own termination penalty follows the rule. Config: `"fall": {"rule": "height_tilt",
  "min_trunk_height": 0.15, "max_tilt_deg": 60}`. **Calibrated (2026-11-15)** with
  `scripts/m1_env_checks.py` on the stock policy (Colab T4, 32 envs per μ, 10 s, vx 1.0): over
  μ 0.2–1.2, walking never goes below 0.264 m trunk height or above 10.7° tilt (≥ 0.287 m and
  ≤ 5.2° for μ ≥ 0.4), and the rule flags 0 walking robots. At μ 0.1 it flags 1 of 13 robots the
  stock rule calls alive — one whose trunk reached 0.02 m, a fall the stock rule misses. A
  zero-action standing robot never trips it (min 0.247 m over 4 s). Re-check on each new policy
  family (M3 pilots): their gait may sit lower.
- Per episode record: θ, region, fall flag, time-to-fall, velocity-tracking error, gait metrics.
- For each fall, store the PRNG keys and the full env state at t_fall − Δ for Δ ∈ {0.25, 0.5, 1.0} s
  *(sensitivity)*. **Implemented (M1):** `drdiag.envs.state_io.save_state / load_state` pickle the
  whole `State` (data, obs incl. history, info incl. every PRNG key and `friction_mu`) plus
  provenance; restore-and-continue is bitwise identical through the full env chain (tested).
  Loading refuses other package versions; `check_replayable` refuses another device kind.
- **Slip vs μ:** the contact-level check is a test (the friction MJX puts into each foot–floor
  contact equals the stored μ). The behavioural check — stance-foot slip speed of a walking policy
  rises monotonically as μ drops — is `scripts/m1_env_checks.py`. Quasi-static physics checks
  (shove, tilted gravity with zero action) do **not** isolate sliding: the Kp = 35 servos yield
  and the spherical feet roll, so the feet move about as much at μ = 1.2 as at 0.3.

## 4. Probing (H1)

- Dataset: activations from evaluation rollouts on common + rare + hole values (+ beyond for
  reporting), all layers, sub-sampled timesteps.
- **Split by episode/seed, never by timestep.**
- Model: ridge regression h_l → θ (standardize h; CV over α). Report R² per layer, **per region**.
- Controls: (a) same probe on a randomly initialized network of the same architecture,
  (b) shuffled labels (shuffle at episode level). H1: R² ≥ τ_probe and clearly above both.
- Also fit at l+1 for the R3 check.
- **Implemented (2026-11-20):** `drdiag.analysis.record` (`record_activations`: rows every `stride`
  steps while the robot is up and after `settle_s`, random commands by default; property, key and
  regions come from the run config via `property_eval`, so payload and friction runs work alike;
  `control_activations`: random-init network, trained normalizer, same observations) and
  `drdiag.analysis.probes` (`fit_probe`: standardize, ridge path from one SVD per fold, outer
  GroupKFold(5) by episode for out-of-fold R², inner GroupKFold(3) for α over 10^-2…10^4; probes
  returned in raw activation units; `probe_layers`: real / shuffled-by-episode / random-init, R², MAE
  and bias per region; beyond rows predicted by the probe fitted on all in-range rows, never fitted
  on). Entry point `scripts/probe_run.py`. Tests: `tests/test_probes.py`.

## 5. Decisive layer via targeted patching (H2)

**Order changed (2026-11-21, payload first):** step 1 is a *set-reading* patch with no donor episode
(`drdiag.analysis.patching`, `scripts/patch_run.py`): hold the true value at a recipient θ, move the
layer along the probe direction every step so the probe reads a target T, and compare with unpatched
robots at θ and at T (paired by reset key and commands). Effect = fraction of the θ→T change in
standardized gait features (height, vx, torque, duty factor, step frequency, swing-foot height, mean
thigh and calf angle) and, separately, in the mean action. Control: K random unit directions moved by
the same amount every step. This is the same intervention as the diagnosis (Variant A) and needs no
phase matching; a dose-response over T is direct evidence of use. The donor/recipient swap below is
step 2. Reason: for payload the gait gap between donors is small (2–3 cm trunk height between 2 and
13 kg), so a phase-matched fraction-of-gap metric on one pair would be noisy.

**Revised after the first payload run (2026-11-30):**
- *Action effect is the primary measure.* The patch changes the policy's belief, not the real
  property. For payload, a policy that acts on the belief over- or under-compensates for a load it
  does not carry, so its gait can move *away* from a truly heavier robot's (first run, H = 15, `input`
  and `h0`: action effect +0.07…+0.69 toward the reference, gait effect −0.16…−1.66, random controls
  ≈ 0 on both). Gait is reported as the physical consequence.
- *Pooled effect with a bootstrap interval* (`patching.pooled_effects`): Σ⟨Δpatch, Δref⟩ / Σ‖Δref‖²
  over all (recipient, target) pairs, 95% interval resampling robots. Per-target fractions divide by
  ‖Δref‖², which explodes for targets close to the recipient.
- *Second direction: mean difference* β (per-unit slope of the layer on the property over the probing
  dataset), patched by (T − r)·β with r the probe reading, with its own matched random controls.
  Probe directions are the best readout but can lean on suppressor units the network does not act
  through; β follows how the layer actually moves with the property, but also carries correlated
  consequences (e.g. sag). Both are compared; the better one at the decisive layer is the one the
  diagnosis uses. `scripts/patch_run.py` prints cos(w, β) per layer.


- Choose donor/recipient pairs (θ_d, θ_r) both in the common region with a **large gait gap**
  (e.g., μ = 0.3 vs 1.0); identical seeds, command, initial state.
- At matched gait phase (from foot-contact timing — there is no phase clock; `06` Q19), for each layer l, replace the recipient's component
  along unit probe direction ŵ with the donor's:
  h_r' = h_r + ((ŵ·h_d − ŵ·h_r)) ŵ   — applied every step over a window of T steps *(pilot)*,
  donor activations taken at matched phase/time.
- Control: K random unit directions u (K ≈ 20), same procedure (component along u replaced; also
  report with matched ‖Δh‖).
- Metric: gait vector g = (stride length, foot clearance, base height, step frequency) over the window.
  Effect = (g_patched − g_r) / (g_d − g_r), per component and on a normalized aggregate.
  Also report action-space change ‖a_patched − a_r‖ relative to ‖a_d − a_r‖.
- H2: some layer with targeted effect ≥ 0.5 while random < 0.1.
- Ablation: whole-layer patch (copies posture/phase too — expected to over-move the gait).
- R3 check: after patching l, the probe at l+1 should read the donor's value.
- Decisive layer L* = earliest layer meeting H2 (record the rule; if none meet it, report the curve).

## 6. Per-fall diagnosis (core)

For every fall in rare / hole / beyond, at each Δ:

0. **Determinism:** unpatched replay from the saved state + stored keys must reproduce the fall at
   the same step. Otherwise label INVALID and stop the pipeline (bug).
1. **Pre-patch reading:** μ̂ = probe at L* just before the fall (and over the Δ window).
2. **Recoverability:** privileged teacher with true θ from the saved state. Falls → UNRECOVERABLE at Δ.
3. **Variant A (main):** every step, h' = h + ((θ_true − μ̂(h)) / ‖w‖²) w at L*. Record OOD distance
   (Mahalanobis vs. training activations at L*). **w and b must be in raw activation units:** the
   probe is fit on standardized h (§4), so convert (w_raw = w_std / σ, b_raw = b − Σ w_std·m / σ)
   before patching, and unit-test that the probe reads θ_true after the patch.
4. **Variant B:** donor patch from successful episodes at the nearest lower and nearest upper
   well-trained values (component along ŵ, every step, phase-matched).
5. **Beyond range only:** clamp patch — set probe reading to the extreme trained value.
6. **Whole-layer patch** from the matched donor (required before calling MISRESPONSE).
7. Label using the table in CLAUDE.md §5; record time gained when a patch delays but doesn't prevent
   the fall.

Open design points for this section (from the 2026-10-19 doc check, see `06`): random-direction
control per fall (Q13), which teacher decides recoverability in the hole (Q14), labels for outcome
combinations the table doesn't cover (Q15).

Output: one row per (fall, Δ) with all outcomes, readings, distances, labels.

**Implemented so far (2026-11-23, `drdiag.analysis.diagnose`, `scripts/m4_diagnose.py`):** steps 0, 1, 3, 5 and the Q13 random control, at every layer (so L* can be chosen afterwards). Each saved State file (one batch, one Δ) is replayed as a whole batch — replays are only bitwise with the recorded batch shape — under: unpatched; Variant A per layer; K = 5 matched random directions per layer; clamp (beyond only). All through one compiled step with per-layer patch slots (06 Q25). A replay runs Δ + 2 s; surviving that is a save. Recorded per (fall, Δ, condition): fell, fall index, time gained, every layer's probe reading (mean while up; over the Δ window), Mahalanobis distance per layer (Ledoit–Wolf on the probe run's in-range activations; p99 of the training rows stored for the OOD flag). `diagnose.label(outcomes, layer)` gives provisional labels (06 Q13, Q15). Not yet: teacher (step 2, 06 Q14), Variant B (step 4) and whole-layer (step 6) — the slots support both (B: target = the donor's reading each step; whole-layer: donor activation); they need donor episodes (06 Q19).

**Implemented (M3) — the inputs:** `drdiag.analysis.evaluate` (`scripts/m3_eval.py`) rolls out the run at
each value of its grid (deterministic action, random commands by default, one episode per env, 20 s),
writes `episodes.parquet` (one row per episode) and, for every fall and Δ, saves the State Δ before the
fall (whole batch, `states/b<batch>_d<Δ ms>.pkl`) plus a `falls.parquet` row. Each saved fall is replayed
once, unpatched, at collection time: `replay_reproduced` must be True (step 0 above). Collection and
replay use the same compiled step (`replay.Stepper`, 06 Q25) and the same batch shape.

**Implemented (2026-12-05) — step 2, recoverability teacher:** `diagnose.teacher_check` (`scripts/m4_teacher.py`). The teacher is a run with `"obs": {"history_len": 1, "privileged": true}`: its actor obs is the newest frame plus the true property value (`go1.ActorObsWrapper(privileged_key=…)`; the property wrapper writes the value at reset and, after an auto-reset, `ResampleOnDone` writes the new episode's value, so the first action of an episode already sees it). For payload it trains on **0–20 kg with no hole and no rare band** (06 Q14: an oracle that covers every test value, so a student fall at 16–20 kg is not called unrecoverable just because the teacher never saw that load); `configs/payload_teacher.json`. From each saved State the teacher starts from the student's simulator state with obs = student's newest frame + θ, and runs Δ + extra_s like the diagnosis. It is a different program, so no bitwise match with collection is needed. `diagnose.label(..., teacher=…)` splits A_FAILS into UNRECOVERABLE (teacher falls) and MISRESPONSE_CANDIDATE (teacher survives; MISRESPONSE once B and whole-layer also fail). Only property_dr properties support the privileged obs so far (friction's wrapper would need the same two writes; `go1.privileged_key` refuses it rather than feed 0). RMA runs (`network_factory.policy_kind` "rma_teacher" / "rma_student") keep the true value in a separate `obs["mu"]` slot instead of appending it (`go1.privileged_mode`), and their teacher check is `diagnose.rma_teacher_check` (`scripts/teacher_check.py`, docs/06 Q38).

**Implemented (2026-12-06) — steps 4 and 6, Variant B and the whole-layer patch:** `diagnose.diagnose` with `Settings.conditions=("B", "whole")` (`scripts/m4_donor.py`, a separate pass over the same fall States, same device kind). Operationalized as follows (06 Q36): **B** sets the estimate, every step, to the policy's own mean probe reading on robots truly carrying the nearest well-trained value below / above the fall's band (hole or rare band edges, from the probe run's activations), instead of a phase-matched donor trajectory; beyond range B is the clamp, and in the common region it is A, so B runs for hole and rare falls only. **Whole-layer** moves every unit by μ_L(θ) − μ_L(θ̂_t) each step (μ_L(v): the layer's mean activation over robots carrying v, interpolated over the probe grid; θ̂_t: the probe's current reading), computed from that step's unpatched activation by running the Stepper twice per step (same program, bitwise). Replacing the layer with another robot's activation was rejected: it would also overwrite the robot's own state. Labels (`diagnose.label(..., teacher=, extra=)`): A fails → B saves → MISRESPONSE_SUBSTITUTE; else whole saves → MISJUDGMENT_WHOLE_LAYER; else teacher falls → UNRECOVERABLE; else MISRESPONSE. B and whole count as saves only with ≤ max_random_saves of A's matched random pushes saving.

**RMA ground truth:** for RMA falls, replace ẑ with e(θ_true) every step → GT label (survive =
misjudgment). Also run Variant A on the RMA policy (probe at the ẑ layer or the first base-policy
layer). Report agreement and Cohen's κ; must reach τ_agree before trusting A on MLP/GRU.

## 7. Fixes (H4, crossover)

Split network at L*: sensing = layers ≤ L*, acting = layers > L*.
- **Sensing-side:** (a) auxiliary head predicting θ from L* (loss weight λ *(pilot)*), (b) longer H,
  (c) oversample θ where the probe was most wrong. Run (a), (b), (c) separately and combined.
- **Skill-side:** freeze sensing layers; fine-tune acting layers on θ values with misresponse falls.
- **Crossover:** apply both fixes to every diagnosed policy.
- **Baselines (equal total env steps incl. pretraining):** uniform DR same range; uniform DR wider
  range; blind oversampling of rare/hole.
- Success: diagnosis-matched fix > mismatched fix and > all baselines on rare/hole/beyond fall rate,
  95% CIs not overlapping.

## 8. Statistics and reporting

- ≥ 5 seeds per cell; 95% bootstrap CIs over seeds (Patterson et al., 2023); report per-seed values.
- Label shares reported by architecture × H × region × Δ.
- Every figure is generated from parquet result tables by a notebook; no numbers typed by hand.
