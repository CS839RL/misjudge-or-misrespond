# Progress

Checklist for the milestones in `docs/05_pilot_plan.md`. Tick an item (`[x]`) when it has
landed **and been verified**, and add the date plus a pointer (file, run dir, result JSON). A
milestone is done only when its **Done when** line holds. Add new items where they belong
rather than at the bottom; record decisions in the docs, not here.

Legend: `[ ]` todo · `[~]` in progress / partially verified · `[x]` done · `[-]` dropped (say why)

---

## Admin / team

- [x] Private Git remote created — 2026-11-14; teammates added 2026-11-15; moved to **github.com/CS839RL/misjudge-or-misrespond** (2026-11-22). Work happens on branches (`<name>/<topic>`)
- [ ] Colab: `GITHUB_TOKEN` secret set up (read-only, fine-grained)
- [~] CHTC account with GPU Lab access (`+WantGPULab`) for each member who runs jobs — Amogh has access (2026-11-15)
- [ ] Pick the CHTC GPU model used for all fall collection + replay (`condor_status -compact -constraint 'TotalGpus > 0'`)
- [x] Property ownership decided (06 Q1): Amogh — friction, Himil — payload, Shivam — motor strength (2026-11-22)
- [ ] Proposal PDF revised: §3.4, §3.5, §4 H4, §5, §6 (02 "Proposal edits"), τ_probe / τ_agree (06 Q4), H3 rationale (06 Q9)

## M0 — Environment setup

- [x] Repo skeleton per CLAUDE.md §6, `git init` — 2026-11-14
- [x] `pyproject.toml` with pinned deps + `uv.lock` (all PyPI: playground 0.2.0, brax 0.14.2, jax 0.9.2, mujoco 3.6.0) — 2026-11-14
- [x] Installs on Mac (CPU, Python 3.12) — 2026-11-14
- [x] Env inspection against the installed version: `scripts/inspect_env.py` → `results/m0_env_inspection.json` — 2026-11-14
- [x] VERIFY items for the env resolved in docs 03/04 (obs layout, ctrl_dt, termination, DR, actuators, friction geoms, PPO defaults, γ) — 2026-11-14
- [x] Env-contract tests (`tests/test_env_contract.py`) pass on Mac CPU — 9/9, 2026-11-14
- [x] Stock-PPO train/eval code: `src/drdiag/train/stock.py`, `scripts/m0_train_stock.py`, `scripts/m0_eval_stock.py` — tiny run trains/saves/reloads on CPU — 2026-11-14
- [x] Determinism smoke test bitwise-equal on Mac CPU (rollout twice; save/restore round trip) — 2026-11-14
- [x] Repo pushed to the remote (github.com/fluorspar20/misjudge-or-misrespond, private); Colab notebook clones it — 2026-11-15
- [x] `notebooks/00_colab_smoke.ipynb`: env-contract tests pass on Colab GPU — 9/9 on Tesla T4 (Python 3.13.16, driver 580.82.07), 2026-11-15
- [x] Stock Go1 policy trained on Colab GPU — Tesla T4, stock config (`num_envs` 8192), 206.4M steps in 3090 s (~51 min), final eval reward 28.64; run dir `MyDrive/drdiag_runs/m0_stock_go1` — 2026-11-15
- [x] `m0_eval.json`: stock policy walks — fall rate 0/64 over 10 s, mean vx 0.973 for command 1.0 (mean |error| 0.043); video looks normal — 2026-11-15
- [x] Determinism smoke test bitwise-equal on Colab GPU — Tesla T4, `impl="jax"` + `--xla_gpu_deterministic_ops=true`: rollout twice and save/restore at step 100 both 0 mismatched leaves — 2026-11-15
- [ ] Decide γ (06 Q5) and activation/distribution (06 Q20)

**Done when:** stock Go1 policy trains on a Colab GPU and walks; all VERIFY items for the env resolved.

## M1 — Env modifications

- [ ] Decide: other stock DR on/off (06 Q7), DR per env vs per episode (06 Q18), fall definition (06 Q17), plus γ (Q5) and network (Q20)
  — all built as config options; agree before M3 pilot training, freeze before M6. Recommendations for
  the team: "M1 Settings: Recommendations" doc (https://claude.ai/artifact/Lgd3cgKwh1MwaZ3nUPreDJ), 2026-11-15
- [x] Friction region sampler (common / rare / hole) replacing the stock DR; unit test: histogram matches spec — `drdiag.envs.samplers`, `tests/test_samplers.py`, 2026-11-15
- [x] Per-episode friction DR (μ in `state.info`, all other stock DR off): `drdiag.envs.friction`; tests: simulator contact friction = stored μ, resampled exactly at episode ends, deterministic (`tests/test_friction_dr.py`); no CPU slowdown vs stock DR; tiny training run works with `configs/m1_friction_stock_net.json` — 2026-11-15
- [ ] Friction ranges are pilot placeholders (03 §1: train [0.2, 1.2], hole [0.45, 0.55], rare [0.9, 1.0], ρ_rare 0.05) — tune in M3 (06 Q3)
- [x] Floor priority kept (wrapper refuses a floor without top priority) and contact friction = set μ (test). Walking slip vs μ **monotonic** on the stock policy (Colab T4, 32 envs/μ, 10 s, vx 1.0): stance slip 0.059 m/s at μ 1.2 → 0.074 at 0.5 → 0.12 at 0.3 → 0.19 at 0.2 → 0.52 at 0.1 (`MyDrive/drdiag_runs/m0_stock_go1/m1_env_checks.json`) — 2026-11-15
- [x] Actor obs without base linear velocity (45-d per step) — `drdiag.envs.go1.ActorObsWrapper`; `make_env` is bit-identical to stock without obs/fall config (tests) — 2026-11-15
- [x] History-stacking wrapper (H configurable), oldest first; doesn't leak across auto-resets (test) — 2026-11-15
- [x] Fall termination per Q17 default (height < 0.15 m or tilt > 60°), drives the env's termination penalty; tests at threshold poses; never fires on a standing robot — 2026-11-15
- [x] Calibrate fall thresholds from the stock policy's walking — kept 0.15 m / 60°: 0 false positives over μ 0.2–1.2 (walking ≥ 0.264 m, ≤ 10.7°); flags a 0.02 m collapse the stock rule misses at μ 0.1 (`m1_env_checks.json`, Colab T4) — 2026-11-15
- [x] State + key save/restore helpers — `drdiag.envs.state_io`; restore-and-continue bitwise identical through the full env chain; refuses other versions / device kind (tests). Normalizer stays in params.pkl — 2026-11-15

**Done when:** sampler histogram matches spec (unit test); slip increases monotonically as μ drops;
fall termination fires on base contact. → **Done 2026-11-15** (fall = calibrated height/tilt rule, 06 Q17).

## M2 — Policy with interventions + determinism tests

- [x] MLP-H Flax policy exposing all activations + `intervention` argument; plugged into Brax PPO — `drdiag.policies.mlp_history` + `interventions` (replace / set_along / swap_component). Same parameter tree as Brax's network; init, outputs, gradients and actions bit-identical to Brax (`tests/test_policy.py`); `drdiag.train.stock` trains with it (tiny run trains + reloads); the M0 params load unchanged — 2026-11-15
- [x] Test: intervention no-op (h' = h) bit-identical to unpatched — every layer, single forward pass and closed-loop rollout, Mac CPU — 2026-11-15
- [x] Test: bitwise replay (same state + keys → same trajectory, twice) — mean and sampled actions, Mac CPU — 2026-11-15
- [x] Test: save/load round trip — State (state_io) + params (brax) saved at step k, loaded, continued → bitwise equal, Mac CPU — 2026-11-15
- [x] Test: replaying a recorded fall without intervention → fall at the same step — Mac CPU — 2026-11-15
  (all five in `drdiag.analysis.determinism`, run by `tests/test_determinism.py` and `scripts/m2_determinism.py`; a replay with the wrong step offset is detected)
- [x] All determinism tests pass on Colab GPU — NVIDIA A100-SXM4-40GB, `notebooks/01_m2_determinism.ipynb`: all five checks pass for the M0 policy (19 / 27 falls replayed at the same step, mean / sampled actions) and a random-init H = 15 policy (133 / 222 falls); 224 envs, 10 s, State saved at 2 s / 0.2 s; ~12 min per policy (`MyDrive/drdiag_runs/m2/`) — 2026-11-15
- [~] CHTC container (pinned image, Menagerie baked in) + submit template in `scripts/chtc/` — written 2026-11-15 (`drdiag.def`, `build.sub`, `package_code.sh`, `run.sh`, `m2_determinism.sub`; how-to in `scripts/chtc/README.md`); not yet built or run on CHTC
- [ ] All determinism tests pass on the chosen CHTC GPU model

**Done when:** all determinism tests pass on a Colab GPU and on the CHTC GPU model chosen for diagnosis.

## M3 — Train pilot policies and collect falls

Friction pilot (Amogh; branch `amogh/m3-friction`). Payload has its own track (Himil, see the Payload section).

- [x] Training resumable from checkpoint (CHTC 12 h / 24 h limits) — `scripts/train.py --resume`, per-segment checkpoint dirs, segments recorded in `config.json`; resume from an earlier checkpoint tested on CPU (not bitwise equal to an uninterrupted run: Brax restores params only) — 2026-11-22
- [x] Pilot configs `configs/m3_friction_h15.json` (2B steps after s0, 06 Q23, Q26) and `configs/m3_friction_h1.json` (200M); first-guess ranges train [0.2, 0.8], rare [0.2, 0.25], hole [0.32, 0.4] (03 §1, 06 Q3) — 2026-11-22
- [x] CHTC job files `scripts/chtc/train.sub` (seeds 0–2, auto-resume) and `eval.sub`; Colab route `notebooks/02_m3_friction.ipynb` — 2026-11-22 (not yet run)
- [x] MLP-H, H = 15, friction, 3 seeds — 2.03–2.06B steps, reward 26–28 (s0 resumed off a plateau; s1, s2 straight through; 06 Q26), Colab A100 — 2026-11-23
- [x] MLP-H, H = 1 (control), 3 seeds — 213M steps, reward 26.3–26.4, Colab A100 — 2026-11-23
- [ ] H = 1 at the H = 15 budget (`configs/m3_friction_h1_2b.json`, 1 seed): is H = 15's extra low-μ brittleness from history or from longer training? (06 Q3)
- [x] Region ranges tuned; chosen values recorded in 03 §1 (06 Q3) — v3: rare 15.6% (H = 15) / 4.5% (H = 1) vs common 1.2% / 0.5%; beyond 76% / 61%; hole 1.0% / 0.4% — no hole effect for friction (decided, reported as a result) — 2026-11-23
- [x] Evaluation sweep over the μ grid → `episodes` parquet table — `drdiag.analysis.evaluate`, `scripts/m3_eval.py`; tested on CPU (`tests/test_evaluate.py`) — 2026-11-22
- [x] Per-fall saved states at Δ ∈ {0.25, 0.5, 1.0} s → `falls` table, each replayed once at collection (`replay_reproduced`; INVALID must be 0) — CPU, 2026-11-22
- [x] Evaluation + fall collection of the pilot policies on one GPU model (Colab NVIDIA A100-SXM4-40GB; replays must use the same model) — 6 runs, 7165 fall States, 0 INVALID — 2026-11-23
- [ ] Dedicated hole sweep for a small hole fall set (~10k episodes over 0.24–0.39 per run, ~20 min each) — replaces "≥ 50 hole falls" for friction
- [x] Re-run `scripts/m1_env_checks.py` on the pilot policies: fall rule 0 false positives and slip monotonic in all 6 runs — 2026-11-23

**Done when:** fall-rate vs μ curve shows elevated falls in rare/hole/beyond and low falls in common;
≥ 50 falls collected in each of hole and beyond.
(Friction, 2026-11-23: rare and beyond met with 232 / 2636 falls; the hole shows no excess for either architecture — a
result, not a tuning failure — so hole falls come from the dedicated sweep.)

## M4 — Probes, patching, first diagnosis

- [x] Activation recording → dataset (split by episode/seed) — Himil, `drdiag.analysis.record` (property-agnostic, works for friction) — 2026-11-20
- [x] Per-layer ridge probes + controls (random-init net, shuffled labels); R² per region — Himil, `drdiag.analysis.probes`, `scripts/probe_run.py` — 2026-11-20
- [x] Probes on the six friction pilots (CHTC A100-80GB, `scripts/chtc/m4.sub`): no layer more readable than a random-init network (06 Q28) — 2026-12-03
- [x] Probe weights converted to raw activation units; test: probe reads θ_true after Variant A patch — `probes.fit_probe`; `tests/test_diagnose.py` — 2026-11-23
- [ ] Gait-phase signal from foot contacts (06 Q19); gait metrics
- [ ] Targeted vs random-direction patching on common-region pairs → decisive layer (or the curve)
- [ ] R3 check: probe at l+1 reads the patched value
- [ ] Decide Q13 (random-direction control per fall), Q14 (recoverability teacher), Q15 (extra labels)
- [~] Recoverability teacher (privileged policy): RMA teacher on [newest frame, true μ] (`configs/rma_friction_teacher.json`, `drdiag.policies.rma`), teacher check on saved falls (`scripts/teacher_check.py`); trained on CHTC (3 seeds, reward ≈ 27), teacher check on all six MLP runs' falls (06 Q38) — 2026-12-06
- [~] Diagnosis pipeline: determinism check, teacher, Variant A, Variant B (both neighbours), whole-layer, clamp — done: determinism check, Variant A, matched random directions (Q13), clamp, OOD distance, at every layer, one compiled program (06 Q25), provisional labels (`drdiag.analysis.diagnose`, `scripts/m4_diagnose.py`); CPU end-to-end. Remaining: teacher, Variant B, whole-layer — 2026-11-23
- [x] Re-collect the friction falls with the patch-slot Stepper — all six pilots on CHTC A100-80GB, 7165 fall States, 0 INVALID — 2026-12-03 (hole sweep still open)
- [x] Population test of A vs its matched random directions over all falls, with the chance level of the per-fall MISJUDGMENT label (`diagnose.paired_saves`, `paired_saves.csv`; 06 Q28 (b)) — 2026-12-02
- [x] Decodability check: linear + MLP probes refitted on a value subset, single samples and moving averages, trained vs random-init (`probes.decodability`, `scripts/decode_check.py`; 06 Q28 (a)) — 2026-12-02
- [x] Friction rerun on all six pilots: decodability, patching (probe + mean-difference, 20 controls), diagnosis along both directions (CHTC, `scripts/m4_pipeline.py`); result: no μ estimate, A ≈ random (06 Q28 decided) — 2026-12-03
- [ ] Friction MLP seeds 3–4 (H = 15, H = 1) trained + M4 (5 seeds, CLAUDE.md §7)
- [~] RMA for friction (06 Q38): teacher, adaptation module (DAgger, `scripts/rma_adapt.py`), student with explicit estimate `z`, M4 on the student incl. exact ẑ → μ swap, `scripts/rma_pipeline.py` + `scripts/chtc/rma.sub`; ran on CHTC, 3 seeds, 0 INVALID; teacher vs student episode fall rates (06 Q38 result) — 2026-12-06
- [~] RMA for payload and motor strength (06 Q39): motor spec on this branch, teacher configs with an `"m4"` section, CPU end-to-end passes for both (0 INVALID); payload ran on CHTC (3 seeds): accurate estimate, teacher = student fall rate; motor (3 seeds): estimate wrong at falls, perfect estimate removes ~6% of beyond falls — 2026-12-10
- [~] Fix experiments without widening the range (06 Q40): pessimistic estimate (z offset), command limiting, rare-band oversampling — ran (60 CHTC jobs, 0 INVALID): command limiting and rare-band oversampling cut falls for every property; cautious estimate helps motor only — 2026-12-11
- [x] Closed-loop command supervisor on the RMA students' own estimate (06 Q41): beyond range it recovers 89% (friction) and 84% (motor) of the always-slow fall reduction with little slowing at easy values; no gain for falls in the first second (rare band, payload) — 2026-12-11
- [ ] First label table for hole and beyond falls with all recorded fields

**Done when:** a first label table exists for hole and beyond falls with all recorded fields, and the
INVALID rate is 0.

## Payload (Δm) — own pipeline, same design as friction

- [x] Per-episode payload DR: `drdiag.envs.property_dr` (generic one-property wrapper, spec `Payload`); Δm in `state.info["payload_kg"]`; tests: standing ground force = (nominal + Δm)·g, resampled exactly at episode ends, deterministic, save/restore through the full env chain bitwise (`tests/test_payload_dr.py`, Mac/Linux CPU) — 2026-11-18
- [x] Training from config (`"payload_regions"`), `configs/payload_h15.json` (placeholder ranges); tiny CPU run trains, saves, reloads — 2026-11-18
- [x] Calibration script `scripts/payload_env_checks.py`; zero-action standing run on CPU: sag ~1.1 cm/kg, collapses from ~4 kg (`06` Q22) — 2026-11-18
- [ ] Calibration with a walking policy (stock M0 policy, GPU): falls, height percentiles, fall-rule false positives vs Δm → choose ranges (`06` Q22)
- [x] Payload pilot policies: MLP-H, H = 15 and H = 1, 2–3 seeds — seeds 0–2, probing / patching / diagnosis (06 Q33, Q34) — 2026-12-05
- [x] Recoverability teacher code: privileged obs (`"privileged": true`), `diagnose.teacher_check`, `scripts/m4_teacher.py`, labels UNRECOVERABLE / MISRESPONSE_CANDIDATE; `configs/payload_teacher.json` (0–20 kg, no hole); tests `tests/test_teacher.py`; tiny CPU run end to end — 2026-12-05
- [x] Payload teacher trained (A40, 200M; falls ≤ 3% at 0–20 kg) and teacher check on seeds 0–2 of H = 1 and H = 15 (06 Q35) — 2026-12-06
- [x] Variant B (band-edge donor reading) and whole-layer mean transport: `diagnose` conditions `B`, `whole`, `scripts/m4_donor.py`, full labels; tests `tests/test_donor.py` (06 Q36) — 2026-12-06
- [x] B / whole-layer runs on the six payload runs, INVALID 0 (seed 0 on its GPU model, seeds 1–2 on the collecting CPU) (06 Q37) — 2026-12-06
- [x] CPU model recorded with falls and States; replays on another CPU model refused (06 Q37) — 2026-12-06

## Motor strength (k) — own pipeline, same design as friction and payload (Shivam; branch `shivam/motor-strength`)

- [x] Implementation decided (06 Q6): servo gain and torque limit × k, damping nominal, one k for all motors — 2026-11-22
- [x] Per-episode motor-strength DR: `property_dr.MotorStrength`, k in `state.info["motor_k"]`; tests: delivered torque = k × nominal below the limit and k × the limit at saturation, damping untouched, resampled exactly at episode ends, deterministic, save/restore through the full env chain bitwise (`tests/test_motor_dr.py`, Mac CPU) — 2026-11-22
- [x] `evaluate.property_env` accepts any `property_dr` type (payload, motor), not only friction — 2026-11-22
- [x] Configs `configs/motor_h1.json` (200M) and `configs/motor_h15.json` (2B, 06 Q26), placeholder ranges; tiny CPU run trains, evaluates (falls saved, 0 INVALID), probes and patches — 2026-11-22
- [x] Calibration script `scripts/motor_env_checks.py` (saturation against each motor's own k-scaled limit); zero-action standing run on CPU: collapses at k ≤ 0.5, 31% at 0.6, 0% at 1.0 (`06` Q6) — 2026-11-22
- [x] Calibration with a walking policy (stock policy retrained on CHTC, random commands): falls 80% at k 0.5, 11% at 0.6, 0% at ≥ 0.7 → ranges v1: train [0.45, 1.1], rare [0.45, 0.5], hole [0.6, 0.7] (`06` Q6) — 2026-11-25
- [x] Motor pilot policies on CHTC, seeds 0–2: H = 1 (213M; reward 26.9 / 27.9 / 24.5) and H = 15 (2.03B; 28.2 / 28.5 / 25.3) — 2026-11-26
- [x] Evaluation sweep + fall collection, all 6 on the A100-80GB: falls rare 5–6% (H = 1) vs 20–24% (H = 15), beyond 47–50% vs 66–71%, common ≤ 1.3%, hole ≤ 1% (no excess); 6886 falls replayed, INVALID 0 (`06` Q30) — 2026-11-26
- [x] Probes and set-reading patches, all 6 (Mac CPU): k readable (H = 1 best h0 R² ≈ 0.84; H = 15 input 0.93), no decisive layer in any policy (targeted ≤ random at h0–h2) (`06` Q29, Q30) — 2026-11-26
- [x] Per-fall diagnosis (M4 code from `amogh/m4-friction`) on all 6, A100-80GB, 0 INVALID: Variant A ≈ random directions in every region and Δ — at chance, as friction (`06` Q30) — 2026-11-26
- [ ] Teacher check (unrecoverable vs misresponse) once it lands in M4

## After the pilot

- [ ] **M5** GRU (decide training stack, 06 Q2) and RMA for the other properties; RMA ẑ→z ground truth vs Variant A agreement ≥ τ_agree (friction RMA moved into M4, 06 Q38)
- [ ] **M6** H sweep and seeds on CHTC; mass and motor strength (06 Q6) by their owners
- [ ] **M7** Fixes (crossover; matched-fix rule 06 Q16), sensing-side ablations, baselines incl. blind oversampling
- [ ] **M8** Analysis, figures from parquet, write-up

---

## Log

- **2026-12-06** — RMA for friction (06 Q38), because the MLP friction policies hold no μ estimate (06 Q28 decided): privileged obs slot `obs["mu"]` (`go1.PrivilegedObsWrapper`, filled by the DR wrappers at reset and on auto-reset), `drdiag.policies.rma` (teacher on [newest frame, μ]; student = adaptation module → `z` → teacher MLP, same policy interface so every M3/M4 script runs on it), `scripts/rma_adapt.py` (DAgger regression), exact ẑ → μ swap and random-estimate controls for 1-d layers in the diagnosis, `scripts/teacher_check.py` (teacher from the MLP runs' saved fall States), `scripts/rma_pipeline.py`, `scripts/chtc/rma.sub`; `train.sub` fixed (NETID override, staging path, SEEDS). `tests/test_rma.py`: slot tracks μ through auto-resets; student with z := μ acts like the teacher; student never reads μ. CPU end-to-end smoke of the whole chain passes (0 INVALID).
- **2026-12-06** — RMA friction results, seeds 0–2 (06 Q38): the student has a real, causal μ estimate (z probe R² 0.78 vs 0.00 random-init; z moves the action fully), but a perfect estimate barely lowers falls — teacher vs student episode fall rate rare 6.6% vs 7.4% (n.s.), beyond 61.5% vs 65.2%; the H = 1 MLP (no estimate) falls as rarely as the teacher. Per-fall z := μ saves at the rate of random estimates. Low-friction falls: skill limit, not misjudgment. `eval.sub` modernised (RUNS queue).
- **2026-12-03** — Friction M4 on all six pilots (CHTC A100-80GB, 7165 falls, 0 INVALID): no layer is more readable than a random-init network (μ ≤ 0.45: H = 15 input 0.15 / avg 0.33; hidden ≤ random); the MLP probe does not help; mean-difference patching moves the action 0.1–0.5 with the same size at the input; Variant A saves falls at the rate of matched random directions (11/128 cells p < 0.05, ~6 expected); MISJUDGMENT at chance. Fall States are 2–4× beyond the training p99 Mahalanobis. Reading: friction policies adapt without an internal μ estimate (06 Q28). Report: `m4_summary.py --md`.
- **2026-12-02** — CHTC route for M4 (Colab had no GPU): `scripts/m4_pipeline.py` runs the whole chain per run (falls → probes → decodability → patching → diagnosis ×2 → summary, resumable), `scripts/chtc/m4.sub` one A100-80GB job per run, `scripts/m4_summary.py` pools over seeds. CPU end-to-end smoke passes. Fixed `m4_diagnose --direction meandiff` (the run record shadowed the `record` module, so meandiff always crashed).
- **2026-12-02** — Merged `himil/patching` (mean-difference direction β, 20 random controls, Mahalanobis, rank test, `m4_diagnose --direction meandiff`) into the friction branch. Added the paired A-vs-random test over falls and the decodability check (06 Q28 (a), (b)); notebook 03 now runs all six friction pilots, both directions, Δ 0.5 / 1 s, 10 controls. Himil's `test_run_patching_untrained_policy` fails on his own branch on the Mac CPU (reading −0.034 for target 0).
- **2026-11-26** — Motor diagnosis (merged M4): falls re-collected with the patch-slot Stepper, 0 INVALID; Variant A
  saves no more than matched random directions (H = 15 rare Δ 1 s: 48% vs 43%), nothing saves at Δ 0.25 s — at
  chance, like friction (06 Q30). Checkpoints archived to staging (one tar per run; staging has a 1000-file limit).
- **2026-11-26** — Motor pilots done (6 policies, evals, probes, patches). H = 15 falls 4× more than H = 1 in
  the rare band; no decisive layer anywhere. Probe bug found for H = 15: near-dead units take 97–100% of the
  probe direction, so h0/h1 patches moved ignored units; same cause as friction (06 Q27); rerun with a scale floor (06 Q29).
- **2026-11-25** — CHTC running for motor strength (`drdiag_v1.sif` built in a batch build job; submit-file
  overrides fixed). Stock policy retrained (`m0_stock_go1_s0`, 206M, reward 28.2); walking calibration →
  motor ranges v1 (06 Q6). H = 1 pilot `motor_h1_s0` started.
- **2026-11-24** — First GPU diagnosis (`m3_friction_h15_s0`, Colab L4): unpatched replays did not reproduce (21% at
  Δ 0.25 s, ~1% at 1 s) — `m4_diagnose.py` lacked the deterministic flag. All collect/replay scripts now set the same
  flags (deterministic ops + no autotuning, `drdiag.xla_flags`), recorded in States and checked. h1 probe blew up
  (R² −6897) from near-dead units; standardization floored. Re-collect + re-run needed (06 Q27).
- **2026-11-23** — M4 friction (`amogh/m4-friction`, merged with `himil/patching`): per-fall diagnosis — unpatched
  check, Variant A, matched random directions, clamp, OOD distance, every layer — through one compiled step with patch
  slots on every layer (06 Q25); provisional labels. Falls must be re-collected once with the new step. Himil's
  `test_run_patching_untrained_policy` fails on his branch too (read 6.006 vs target 6.0 at atol 1e-3).
- **2026-11-23** — All six friction pilots done (H = 15 and H = 1, 3 seeds each, Colab A100): 0 INVALID over 7165
  fall States. H = 15 falls 3.5× more in the rare band (15.6% vs 4.5%) and more beyond (76% vs 61%), tracks better
  at high μ; no hole effect for either (decided: report it). Control queued: H = 1 at 2B (06 Q3).
- **2026-11-22** — `m3_friction_h15_s0` final (2.06B, reward ≈ 27): tracks better than H = 1 on high μ but
  falls more at low μ (rare 11.2% vs 4.4%, beyond 75% vs 59%); hole 0.6%, again no excess. 1289/1289 fall
  replays reproduced on the A100 (06 Q3).
- **2026-11-22** — `m3_friction_h15_s0` at 1B steps is undertrained (reward 19.7 vs 26.4 for H = 1;
  tracking error 0.44 vs 0.14 m/s; common-region falls 1–6%). Resumed: walking from ~1.2B (25–27); H = 15 budget
  set to 2B for all seeds; resume can change the budget (`stock.check_resume_cfg`); re-running an evaluation clears the old one (06 Q26).
- **2026-11-22** — Ranges v3 on `m3_friction_h1_s0`: rare band 4.4% vs common 0.2%, beyond 34–100%, hole 0.5%
  (no excess again; a property of friction for H = 1). v3 kept; remaining pilot runs started.
- **2026-11-22** — First friction pilot (`m3_friction_h1_s0`, ranges v2, Colab A100): walks (reward 26.3 in
  14 min), fall rule 0 false positives, falls 100/80/14% at μ 0.05/0.1/0.15, rare band 3.6%, hole 1% (no
  excess over common). Ranges v3 (06 Q3); fixed region labels at range edges (float32 0.8 counted as beyond).
- **2026-11-22** — Repo moved to CS839RL; ownership: Amogh friction, Himil payload, Shivam motor strength.
  M3 friction code on `amogh/m3-friction`: resumable training, pilot configs (H = 15 at 1B steps after
  Himil's Q23 finding), evaluation sweep + fall collection with replay check, CHTC train/eval jobs, Colab
  notebook. Found that two differently compiled rollouts of the same dynamics diverge on CPU, so fall
  collection and replay share one compiled step (docs/04 §Determinism, 06 Q25).
- **2026-11-15** — M2 determinism checks all pass on a Colab A100 (M0 policy and random-init H = 15).
  Remaining M2: CHTC container + the same checks on the chosen CHTC GPU model.
- **2026-11-15** — M2 started. MLP-H policy network with activations + interventions, bit-identical to
  Brax's network (the M0 params load unchanged); rollout/replay helper; the five determinism checks
  pass on Mac CPU (57/57 tests). Next: run `notebooks/01_m2_determinism.ipynb` on Colab, then CHTC.
- **2026-11-15** — M1 done. Fall thresholds 0.15 m / 60° calibrated on the stock policy (0 false
  positives over μ 0.2–1.2). Next: M2.
- **2026-11-15** — Slip vs μ monotonic on the stock policy. Friction barely matters above μ ≈ 0.5,
  and the stock policy (trained 0.4–1.0) doesn't fall at 0.3, so the placeholder hole / rare band
  likely sit where nothing happens (06 Q3). Waiting on height/tilt percentiles to calibrate the fall rule.
- **2026-11-15** — M1: actor obs (no linvel) + history, height/tilt fall rule, state save/restore and
  `configs/m1_friction_h15.json` (tiny run trains, evals, replays bitwise on CPU). 40/40 tests on CPU.
  Remaining M1: run `scripts/m1_env_checks.py` on the stock policy (needs its run dir from Drive).
- **2026-11-15** — M1 started with the recommended defaults. Friction region sampler and per-episode
  friction DR implemented and tested. Found that Playground's auto-reset keeps `info` and restarts from
  a cached first state, so resampling sits above it. 25/25 tests pass on Mac CPU.
- **2026-11-15** — Stock Go1 policy trained on a Colab T4 (~51 min for 206.4M steps, 8192 envs fit
  in 15 GB) and walks (0/64 falls, vx 0.97 for a 1.0 command). GPU determinism smoke test bitwise-equal.
  Colab runs Python 3.13 (Mac: 3.12). Colab's preinstalled CUDA-13 jax plugin caused a harmless
  "PJRT_Api already exists" error; the notebook now uninstalls it. All M0 checks pass; only the γ
  (Q5) / activation (Q20) decisions remain. Next: M1 decisions (Q7, Q17, Q18), then the friction sampler.
- **2026-11-14** — M0 started. Found that `playground` ≥ 1.0 on PyPI is a PyTorch rewrite without
  Go1; first pinned the JAX `rss2025` subpackage + brax `main` from git, then switched to all-PyPI
  pins (playground 0.2.0, brax 0.14.2, jax 0.9.2, mujoco 3.6.0; docs/04). Env facts verified and
  pinned by tests; stock train/eval runs on CPU; CPU determinism smoke test passes. Next: push repo,
  run `notebooks/00_colab_smoke.ipynb` on Colab.
