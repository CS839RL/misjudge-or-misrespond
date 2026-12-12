# CLAUDE.md — Misjudge or Misrespond?

Course project for **Advanced Topics in Reinforcement Learning, Fall 2026 (UW–Madison)**.
Team: Himil Vasava, Amogh Dixit, Shivam Mittal. Property owners: Amogh — friction, Himil — payload,
Shivam — motor strength. Repo: github.com/CS839RL/misjudge-or-misrespond; work on `<name>/<topic>` branches.

This file is the entry point for Claude Code. It holds the decisions and rules that must
not drift. Details live in `docs/` — read the relevant doc before working on that part.

| Doc | Read it when |
|---|---|
| `docs/01_proposal.md` | You need the original goals, hypotheses, MDP spec |
| `docs/02_review_and_revisions.md` | You touch the diagnosis, patching, or fix experiments (lists every agreed change to the proposal and why) |
| `docs/03_methodology.md` | You implement probes, patching, replay, labels, fixes, or evaluation |
| `docs/04_infrastructure.md` | You touch the simulator, training stack, CHTC jobs, determinism |
| `docs/05_pilot_plan.md` | You need to know what to build next and what "done" means |
| `docs/06_open_questions.md` | Something is undecided — check here before guessing, and add to it |
| `progress.md` | You need to know what is done / next — tick items there as work lands |

---

## 1. The project in one paragraph

We train proprioceptive legged-locomotion policies (Unitree Go1, MuJoCo Playground) with
domain randomization over one hidden physical property at a time — ground friction μ,
payload mass Δm, or motor strength k. The training distribution for each property has a
**common** region, a **rare band** (under-sampled), a **hole** (never sampled, values on
both sides are), and we test **beyond range**. We then look inside the policies:
(1) where is the property linearly readable (probes), (2) at which layer does that estimate
causally drive the gait (targeted activation patching → the *decisive layer*),
(3) for each individual fall in rare/hole/beyond conditions, was it a **misjudgment**
(wrong estimate) or a **misresponse** (right estimate, wrong action) — decided by replaying
the exact fall from a saved simulator state with the estimate corrected — and
(4) does a fix chosen from that diagnosis (sensing-side vs acting-side) beat simply
widening the randomization range.

## 2. Current status (2026-11-15)

- Proposal written and reviewed. Review found issues that are now **agreed revisions**
  (see §4 and `docs/02_review_and_revisions.md`). The proposal PDF itself has not yet been
  updated — Sections 3.4, 3.5, 5, 6 need edits.
- Simulator chosen: **MuJoCo Playground (MJX/JAX)**, Go1 joystick flat-terrain env.
- **M0 done** except the γ / network decisions (`progress.md`): stock Go1 policy trains on a Colab
  T4 and walks; GPU determinism smoke test is bitwise-equal.
- **M1 done** (`progress.md`): friction sampler + per-episode friction DR, actor obs (no linvel)
  + history, calibrated height/tilt fall rule, state save/restore; slip rises monotonically as μ
  drops. Friction-range data for Q3 in `docs/06`.
- **M2 in progress:** MLP-H policy with activations + interventions (`drdiag.policies`), bit-identical
  to Brax's network; determinism checks pass on CPU and a Colab A100. Remaining: CHTC container + GPU run.
- **M4 friction (branch `amogh/m4-friction`):** per-fall diagnosis (Variant A, random control, clamp) built
  on Himil's probes/patching; ran on all six pilots on CHTC (2026-12-03): the MLP friction policies hold no μ
  estimate (no layer beats a random-init network; A saves no more than random) — `docs/06` Q28 decided. Friction
  diagnosis moves to an RMA policy with an explicit estimate `z` + privileged-teacher check (`drdiag.policies.rma`,
  `scripts/rma_pipeline.py`, `scripts/chtc/rma.sub`; `docs/06` Q38).
- **M3 friction (branch `amogh/m3-friction`):** resumable training, pilot configs, evaluation sweep +
  fall collection, CHTC train/eval jobs — code done and tested on CPU; pilots running on Colab (h1 s0 walks; h15 needs ~1.1B to start walking; budget 2B — `docs/06` Q26).

## 3. Locked decisions

1. **Simulator: MuJoCo Playground, JAX/MJX version**, not Isaac Lab. Isaac Sim does not
   support GPUs without RT cores (A100/H100 — most of CHTC and Colab). Playground is JAX, runs
   on any CUDA GPU, and the MJX state is a pytree, so save/restore for replay is trivial.
   - **`playground` ≥ 1.0 on PyPI is a different product** (PyTorch + MuJoCo Warp, no Go1, no
     quadruped locomotion). We pin **`playground==0.2.0`**, the last JAX/MJX release, with
     brax 0.14.2 and **jax 0.9.2** (brax 0.14.2 breaks on jax ≥ 0.10). All deps come from PyPI
     and are pinned in `pyproject.toml` + `uv.lock`. Never `pip install playground` unpinned.
   - **Always `impl="jax"`.** The Go1 env's default config says `impl="warp"`; MuJoCo Warp's
     GPU kernels use atomics, are not covered by XLA's determinism flag, and make no
     determinism promise. `drdiag.train.stock.resolve_configs` refuses anything else.
2. **Robot: Unitree Go1** quadruped, Playground env `Go1JoystickFlatTerrain` (verified).
   Humanoids are out of scope.
3. **Friction first.** Build the full pipeline end-to-end on friction with one architecture
   (MLP + history) before adding mass, motor strength, GRU, RMA.
4. **Training: Brax PPO** (native to Playground). Policies are Flax modules. Interventions
   are implemented as an **explicit argument to the policy's forward function**, not
   PyTorch hooks. Probes use scikit-learn on activations exported to NumPy.
   (GRU training stack is an open question — Brax PPO is feed-forward; see `06`.)
5. **Each policy randomizes exactly one property**; the other two stay at nominal.
6. **Main diagnosis = probe-set patch to μ_true** (Variant A), applied **every step** from
   the saved state. The nearest-well-trained-value donor patch (Variant B) is secondary.
   Labels come from the A/B/teacher pattern in §5.
7. **The fix experiment is a crossover**: both fixes applied to every policy; success means
   the diagnosis-matched fix beats the mismatched one *and* the baselines.
8. **Compute: Mac (M1, CPU) + Colab Pro + CHTC.** The Windows RTX 4060 laptop is not used
   (no WSL; JAX has no native-Windows CUDA). Mac = coding, CPU tests, analysis; Colab =
   interactive GPU checks; CHTC = all real runs and the canonical determinism tests.

## 4. Agreed revisions to the proposal (short form)

| # | Problem | Revision |
|---|---|---|
| R1 | "Correct estimate" from nearest trained value is the estimate *for a different μ*; in the hole it can rescue a true misresponse (conservative low-μ gait), biasing toward misjudgment. Beyond range it is just clamping. | Variant A: move activation along probe direction w until probe reads μ_true. Keep donor patch (both neighbours) as Variant B. "Saved by clamping" is its own label beyond range. |
| R2 | Any failure of the method (partial direction, one-shot patch, unrecoverable state) gets labeled misresponse. | Patch every step; teacher-with-true-params recoverability check → "unrecoverable" label; misresponse requires whole-layer patch to also fail. |
| R3 | Subspace patching can activate dormant pathways (Makelov et al., ICLR 2024). | Verify next-layer probe reads the patched value; consider DAS; cite Makelov et al. and Zhang & Nanda (ICLR 2024). |
| R4 | Fix experiment doesn't test "diagnosis tells you how to fix." Sensing fix bundles 3 changes. | Crossover design; ablate aux-loss / longer H / oversampling separately; add "blind oversampling" baseline; count pretraining steps in the budget. |
| R5 | Design gaps | Report probe R² per region (saturation at high μ); H=1 is a control; pick donor pairs with large gait gap and also report action-space change; state H3 rationale; drop/qualify the low-μ-vs-weak-motor identifiability point (we never co-randomize). |

Full reasoning: `docs/02_review_and_revisions.md`.

## 5. Diagnosis labels (the core output)

For each fall, from a saved state Δ seconds before the fall, with deterministic replay:

| Check | Result | Label |
|---|---|---|
| Unpatched replay | does not reproduce the fall | **INVALID** — determinism bug, stop |
| Privileged teacher (true params) from saved state | also falls | **UNRECOVERABLE at Δ** (try earlier Δ) |
| A: probe-set estimate to μ_true, every step | survives | **MISJUDGMENT** |
| A fails, B (donor from nearest well-trained value) survives | — | **MISRESPONSE, substitute exists** |
| A fails, B fails, whole-layer patch fails | — | **MISRESPONSE** |
| Beyond range, only the clamp-to-extreme patch survives | — | **SAVED BY CLAMPING** |
| Survives longer but still falls | — | record time gained, keep base label |

Always record: pre-patch probe reading, distance of patched activation from training
activations (Mahalanobis; flag OOD patches), which B neighbour (lower/upper) saved it.

## 6. Repo layout

Created in M0 (most subpackages still empty); follow this unless there's a reason not to
(then update this file).

```
CLAUDE.md
README.md                   # setup + common commands (for humans); keep in sync
progress.md                 # milestone checklist — tick items as they land
docs/                       # context docs (this set)
pyproject.toml              # pinned deps (playground 0.2.0, brax 0.14.2, jax 0.9.2); uv.lock
src/drdiag/
  envs/        go1 wrapper, property samplers (common/rare/hole/beyond), history stacking,
               DR for μ / Δm / k, fall termination, state save/restore helpers
  policies/    mlp_history.py, gru.py, rma.py — all expose activations + intervention arg
  train/       PPO entry points, configs, checkpointing
  analysis/    record.py (activation datasets), probes.py, patching.py, replay.py,
               diagnose.py (labels), gait_metrics.py
  fixes/       sensing-side (aux loss, longer H, oversample), skill-side (freeze + finetune)
configs/       one config per experiment; every run is reproducible from its config
scripts/       entry points (inspect_env.py, m0_train_stock.py, m0_eval_stock.py, …)
scripts/chtc/  HTCondor submit files, container definition, sweep generators
notebooks/     Colab notebooks: GPU smoke runs, analysis + figures
tests/         env contract (upstream facts), determinism, sampler, intervention no-op
results/       gitignored; tidy parquet tables keyed by run_id
runs/          gitignored; local run dirs (config.json, params.pkl, checkpoints/)
```

Setup: `uv sync --extra dev` (Mac, CPU jax); on Colab/CHTC `pip install -e ".[cuda,dev]"`.
Tests: `uv run pytest` (~6 min on the M1 CPU, mostly JIT compiles); `uv run pytest -m "not slow"`
for the quick subset.

## 7. Conventions

- **Config-driven.** Every training/eval run is fully specified by a config file + seed and
  writes that config next to its checkpoint. No hidden defaults in scripts.
- **Seeds everywhere** (JAX PRNG keys threaded explicitly; command sampling and pushes must
  be reproducible on replay). Evaluation uses the **deterministic (mean) action**.
- **Statistics:** ≥5 seeds per cell (Patterson et al. 2023), 95% bootstrap CIs, report
  per-seed values alongside means.
- **Results** are tidy tables (one row per episode / fall / probe-layer) in parquet, keyed by
  `run_id`, so analysis never re-runs simulation.
- **Probe splits are by episode (or seed), never by timestep** — timesteps within an
  episode are autocorrelated and leak.
- Mac for code + CPU tests (small env counts), Colab for interactive GPU checks and
  analysis, CHTC for sweeps. Diagnosis (fall collection + replay) runs on **one fixed CHTC
  GPU model**; record the GPU model in every results row.

## 8. Pitfalls that silently corrupt results

- **MuJoCo friction mixing:** contact friction is the *max* of the two geoms' friction by
  default. The stock Go1 scene avoids this: the floor has `priority="1"`, so the floor's
  friction and condim win (MJX honours priority per step). **Keep the floor priority** when
  randomizing μ, and still verify by measuring slip vs μ.
- **GPU nondeterminism:** every script that collects or replays falls calls
  `drdiag.xla_flags.set_replay_flags()` before jax starts (deterministic ops + autotuning off, so a
  fall collected in one process replays in another — 06 Q27); use `impl="jax"` (§3.1); verify
  bitwise-identical unpatched replays before trusting any diagnosis (INVALID must be 0).
  On CPU the processor model is part of the device: XLA compiles for the host CPU, so falls
  collected on one CPU model do not replay bitwise on another (checked via `provenance.cpu_model()`, 06 Q37).
- **Patching once is not patching.** History stacking recomputes the estimate next step;
  GRU hidden state carries the old one. Re-apply the intervention every step.
- **Intervention no-op test:** patching with the activation's own value must reproduce the
  unpatched rollout exactly (`drdiag.analysis.determinism`, every layer). Interventions on an unknown
  layer name raise instead of silently patching nothing.
- **Same compiled program for replay (verified):** two differently compiled rollouts of the same
  dynamics diverge after a few dozen steps. Collect and replay falls with one compiled step
  (`drdiag.analysis.replay.Stepper`, patch slots on every layer — patches are slot data, never a new program)
  and the same batch shape. Changing the Stepper means re-collecting falls: bump `STEPPER_VERSION` (06 Q25).
- **Replay action keys:** the action key at global step t is `fold_in(act_key, t)`; a replay from a
  State saved at step k must pass `t0=k` (`drdiag.analysis.replay`), or sampled actions differ.
- **Observation leakage (verified):** the stock actor obs `state` (48-d) starts with the
  noisy **local base linear velocity** (dims 0:3) — strip it. Layout: linvel 0:3, gyro 3:6,
  gravity 6:9, joint pos − default 9:21, joint vel 21:33, last action 33:45, command 45:48.
  There is **no gait-phase clock**. The "last action" slice lags one step (obs after step t
  holds a_{t−1}). `drdiag.envs.go1.ActorObsWrapper` strips it and stacks history; build every
  env with `drdiag.envs.go1.make_env` so training, eval and replay see the same obs and fall rule.
- **Fall definition (verified):** stock termination is upside-down only (`upvector_z < 0`),
  and the stock flat scene is "feetonly" — the trunk has collisions disabled and *cannot*
  touch the floor. "Base touches ground" needs a scene change or a height/tilt rule
  (`docs/06` Q17). Use one definition everywhere — the run config's `"fall"` section, applied by
  `make_env` (default: height < 0.15 m or tilt > 60°, calibrated on the stock policy — `docs/03` §3).
- **Stock DR is not "one property":** it randomizes floor μ U(0.4, 1.0), torso mass ±1 kg,
  all link masses ×U(0.9, 1.1), CoM, joint offsets, joint friction, armature. Replace it.
  It is also sampled **once per env at wrapper construction** — not per episode (`docs/06` Q18).
  Our replacement, `drdiag.envs.friction`, changes only floor μ and resamples it every episode; μ
  lives in `state.info["friction_mu"]`, so saved states carry it.
- **Auto-reset keeps `info` (verified):** Playground's default auto-reset restores a cached first
  `data`/`obs` per env and leaves `info` as it was. Anything that must change per episode has to be
  handled above the auto-reset wrapper.
- **Replay needs the obs normalizer:** Brax PPO trains with `normalize_observations=True`;
  the normalizer statistics are part of the params and must be applied at replay.
- **Budget accounting:** fine-tuned policies include their pretraining steps.

## 9. Working with Claude in this repo

- Before coding a component, read the matching doc section; if the code would deviate
  from it, say so and update the doc in the same change.
- Anything marked **VERIFY** in the docs is an assumption about Playground/Brax APIs that
  must be checked against the installed version before relying on it.
- Add new undecided items to `docs/06_open_questions.md` instead of picking silently.
