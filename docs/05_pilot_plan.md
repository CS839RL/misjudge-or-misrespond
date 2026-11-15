# 05 — Pilot plan (friction, MLP-H, Go1)

Goal of the pilot: run the whole pipeline once, end to end, on friction with one architecture, and
prove that the diagnosis is technically sound (deterministic replay, working interventions). Then
scale out.

Each milestone has a "done when" — don't move on until it holds. Track status in `/progress.md`.

## M0 — Environment setup
- Repo skeleton per CLAUDE.md §6; `pyproject.toml`; pinned versions of jax, mujoco, mujoco_mjx,
  playground, brax, flax, scikit-learn, pandas/pyarrow.
- Install on the Mac (CPU) and on Colab (GPU); load the Go1 joystick env; train the stock policy
  (`notebooks/00_colab_smoke.ipynb`).
- Inspect and document (in 03/04, remove the VERIFY tags): actor obs contents, ctrl_dt, termination
  conditions, existing DR function, actuator type, friction geoms, default PPO hyperparameters, γ.
  (`scripts/inspect_env.py`, pinned by `tests/test_env_contract.py` — done 2026-11-14.)
- **Done when:** stock Go1 policy trains on a Colab GPU and walks; all VERIFY items for the env resolved.

## M1 — Env modifications
- Friction region sampler (common / rare / hole) replacing the stock DR (which also randomizes
  masses, CoM, joint params); other DR off or at nominal for Δm and k (decide whether to keep sensor
  noise — see 06 Q7). Decide per-env-fixed vs per-episode sampling (06 Q18).
- Strip base linear velocity from the actor obs.
- Fix friction mixing (feet vs floor) and verify effective μ by measuring slip vs μ.
- History stacking wrapper (H configurable).
- Fall termination per 06 Q17 (stock scene: trunk can't touch the floor).
- State + key save/restore helpers.
- **Done when:** sampler histogram matches spec (unit test); slip increases monotonically as μ drops;
  fall termination fires per the chosen rule (height/tilt by default, `06` Q17) and never on a
  walking robot.

## M2 — Policy with interventions + determinism tests
- MLP-H Flax policy exposing all activations and an `intervention` argument; plugged into Brax PPO.
- Tests: no-op intervention identity; bitwise replay; save/load round-trip.
- **Done when:** all three determinism tests pass on a Colab GPU and on the CHTC GPU model chosen
  for diagnosis.

## M3 — Train pilot policies and collect falls
- Train MLP-H (H = 15 to start, then H = 1 as control) on friction, 2–3 seeds on CHTC (or Colab).
- Tune region ranges so rare/hole/beyond have frequent-but-not-universal falls; record chosen values
  in 03 §1.
- Evaluation sweep over the μ grid; store episodes table and per-fall saved states.
- **Done when:** fall-rate vs μ curve shows elevated falls in rare/hole/beyond and low falls in common;
  ≥ 50 falls collected in each of hole and beyond.

## M4 — Probes, patching, first diagnosis
- Per-layer probes with controls, R² per region.
- Targeted vs random patching on common-region pairs → decisive layer (or the curve if none).
- Diagnosis pipeline on collected falls: determinism check, teacher recoverability (stub with a
  privileged policy trained on true μ if RMA isn't ready), Variants A and B, whole-layer, clamp.
- **Done when:** a first label table exists for hole and beyond falls with all recorded fields, and the
  INVALID rate is 0.

## After the pilot (scale-out)
- M5: GRU and RMA (RMA gives the ground-truth check; prioritize it — the τ_agree validation gates the
  MLP/GRU results).
- M6: H sweep and seeds on CHTC; mass and motor strength by their owners.
- M7: fixes (crossover) and baselines.
- M8: analysis, figures, write-up.

## Suggested ownership (to confirm)
Each member owns one property; shared-code pieces could be split as: envs/samplers + determinism;
policies + training (incl. RMA/GRU); analysis (probes/patching/diagnosis).
