# 04 — Infrastructure

## Simulator: MuJoCo Playground (decided)

- JAX/MJX-based; trains locomotion policies in minutes on one GPU.
- **Packaging (checked 2026-11-14).** `playground` 1.0 (PyPI, 2026-11-06) is a PyTorch + MuJoCo Warp
  rewrite with **no Go1 / no quadruped locomotion**. We pin the last JAX/MJX release,
  **playground 0.2.0** (2026-03-16), with **brax 0.14.2** (2026-03-15). brax 0.14.2 calls
  `jax.device_put_replicated`, which jax removed in 0.10.0, so jax stays on **0.9.2**; mujoco /
  mujoco-mjx 3.6.0 are from the same window, flax 0.12.6, orbax-checkpoint 0.12.10, warp-lang 1.19.0.
  Everything is from PyPI; see `pyproject.toml`, and `uv.lock` is committed.
  - Rejected alternatives (2026-11-14): the `rss2025/` subpackage of the Playground repo (same Go1
    code, but its own lockfile pairs brax 0.14.2 with jax 0.12, which crashes in `ppo.train`) +
    brax `main` from git — worked, but needed two git pins to an untested combination.
  - Unblocking newer jax needs a brax release after 0.14.2 (the fix is on brax `main` since
    2026-03-25). Not needed for this project; don't bump mid-project.
- Playground clones MuJoCo Menagerie (pinned SHA) into its package dir on first `registry.load`
  — needs `git` + network; the CHTC container must do this at build time.
- Go1 joystick env (flat terrain) randomizes friction, masses, CoM, joint offsets/friction/armature
  and adds sensor noise; pushes are **off** by default. We replace its DR with our region sampler
  (and add Δm / k DR for those policies). Facts are pinned by `tests/test_env_contract.py`.
- MJX simulator state is a JAX pytree → save = `jax.device_get` + pickle; restore = `jnp.asarray`.
  All env randomness (command resampling, obs noise, pushes) is drawn from `state.info["rng"]`, so
  saving the full `State` saves the RNG too. Verified bitwise on CPU in M0.
- Training via `brax.training.agents.ppo.train(environment, network_factory=…,
  randomization_fn=…, wrap_env_fn=wrapper.wrap_for_brax_training, …)` — verified; see
  `src/drdiag/train/stock.py`. Stock Go1 PPO: 200M steps, 8192 envs, γ = 0.97, obs normalization on.

**Why not Isaac Lab:** Isaac Sim does not support GPUs without RT cores (A100/H100), which is most of
CHTC and Colab; its listed minimum is RTX 4080 / 16GB VRAM, above our RTX 4060 8GB.

## Hardware split

| Machine | Use |
|---|---|
| Mac M1 16GB (local, CPU jax) | Development: env edits, unit/contract tests with small env counts, tiny training runs (plumbing only), replay/patch code, probes on exported activations |
| Colab Pro (GPU) | Interactive GPU checks: stock training (M0), GPU smoke tests, exploration notebooks, figures. GPU model varies per session → its determinism results are smoke tests only. Not for sweeps (sessions get cut; write to Drive). |
| UW CHTC (HTCondor) | Real runs: seed sweeps, architecture × H × region grids, fixes; canonical determinism tests; all fall collection + replay on one fixed GPU model. Apptainer container (`scripts/chtc/`). |

The Windows RTX 4060 laptop is **not** used: JAX's CUDA builds are Linux-only and we don't use WSL.

### CHTC notes
- Request GPUs in the submit file (`request_gpus = 1`) and opt in to the shared GPU Lab
  (`+WantGPULab = true`). GPU type/memory via capability and memory requirements (see CHTC GPU guide).
- Shared GPU Lab job limits: short = 12 h, medium = 24 h → **checkpoint well within 12 h**; make
  training resumable from the last checkpoint.
- Since April 2026, `condor_ssh_to_job` is unavailable on shared GPU machines; interactive GPU jobs
  (`condor_submit -i`) max 4 h. → log to files / W&B; never rely on attaching to a running job.
- **Implemented (M2):** Apptainer image `scripts/chtc/drdiag.def` = python:3.12-slim + the exact pins from
  `uv.lock` (`scripts/chtc/requirements.txt`, installed with `--require-hashes`; a test keeps it in sync)
  + Menagerie baked in at build time (jobs need no network). CUDA libs are the nvidia-* pip wheels; the
  host supplies the driver. Built in an interactive build job (`build.sub`), stored in `/staging/<n>/<netid>/` (`<n>` = first letter of the NetID)
  as `drdiag_vN.sif` (bump N when the lock changes). Project code is not in the image: each job ships the
  committed tree as a tarball (`package_code.sh`, refuses a dirty tree) and records the commit
  (`DRDIAG_GIT_COMMIT`). Step-by-step: `scripts/chtc/README.md`. **VERIFY on first use:** the
  `osdf:///chtc/staging/...` image URL and the `require_gpus = (DeviceName == ...)` attribute name.
- One job = one (config, seed). Sweeps are generated as a list of configs + a queue statement.
- **Implemented (M3):** `scripts/chtc/train.sub` (one job per seed, always `--resume`, output transferred
  on exit *or eviction*, `RESUME=1` sends the run dir back in) and `scripts/chtc/eval.sub` (sweep + fall
  collection; set `GPU_MODEL` for diagnosis falls). **VERIFY on first use:** `when_to_transfer_output =
  ON_EXIT_OR_EVICT` in the container universe.

## JAX intervention design

- Policies are Flax modules whose `__call__` takes `intervention: Optional[Intervention]` and returns
  all intermediate activations in `aux`. Interventions are pure functions h → h' applied at a named
  layer, so they compose with `jit`/`vmap`/`lax.scan` and patched rollouts stay fast.
- The rollout used for replay is a `lax.scan` over (env.step ∘ policy) (`drdiag.analysis.replay`). The
  intervention is a jit *argument* (a pytree: layer + function static, arrays as data, optional
  per-step time axis), so one compiled function serves every fall / target for a given layer and
  intervention type.
- Activation datasets are exported to NumPy/parquet for scikit-learn probes.

## Determinism

- Set `XLA_FLAGS=--xla_gpu_deterministic_ops=true` for all replay/diagnosis runs (training can stay
  fast if it isn't used for replays — but evaluation/fall collection must be deterministic). The flag
  exists in current XLA (checked at HEAD 2026-10-19). It does **not** cover MuJoCo Warp kernels →
  always `impl="jax"`.
- M0 smoke test (`scripts/m0_eval_stock.py`): rollout twice → bitwise equal; save at step k,
  restore from bytes, finish → bitwise equal to the uninterrupted rollout. Passes on Mac CPU and a
  Colab T4.
- **M2 checks** (`drdiag.analysis.determinism`; `tests/test_determinism.py`, `scripts/m2_determinism.py`):
  replay twice, no-op intervention at every layer, intervention has an effect, save/load of State +
  params, fall replay. Pass on Mac CPU and a Colab A100-SXM4-40GB (2026-11-15); CHTC pending.
- Deterministic mean action at evaluation; store all PRNG keys (command resampling, pushes, noise).
- Tests (must pass before any diagnosis):
  1. Same state + same keys → bitwise-identical trajectory (twice, and after save/load round-trip).
  2. Intervention no-op (h' = h) → identical to unpatched.
  3. Replaying a recorded fall without intervention → fall at the same step.
- Check across GPU types: a fall recorded on one CHTC GPU model must be replayed on the same model
  (or verify cross-device reproducibility). Record the GPU model in every results row.
- **Same compiled program (found 2026-11-22, 06 Q25):** bitwise replay holds for re-running the *same*
  jitted program. Two rollouts of the same dynamics compiled differently (one also computed a tracking
  error inside its loop) diverged after a few dozen steps on CPU. Fall collection therefore measures,
  saves States and replays with one compiled control step (`drdiag.analysis.replay.Stepper`) and the same
  batch shape. The M2 checks still pass because their programs happen to agree; don't rely on that.
- **Across processes (found 2026-11-24, 06 Q27):** a fall collected in one process must replay in another (collection and diagnosis are separate scripts). The first GPU diagnosis (`m3_friction_h15_s0`, Colab L4) reproduced only ~21% of falls at Δ = 0.25 s and ~1% at 1 s, because `m4_diagnose.py` did not set the deterministic-ops flag (its program differed from collection's). Every script that collects or replays falls now calls `drdiag.xla_flags.set_replay_flags()` first: deterministic ops **and** `--xla_gpu_autotune_level=0` (no timing-based kernel choice at compile time, which can differ between processes). States record the flags; diagnosis refuses a mismatch. CPU tests can't catch this (the flags only act on GPU).
- **Training resume is not bitwise:** Brax restores normaliser/policy/value params only (fresh optimiser
  state, env states, step counter). `scripts/train.py --resume` trains the remaining steps and records each
  segment in `config.json["segments"]`; training needs no bitwise determinism, only evaluation and replay do.

## Logging and results

- W&B (or local TensorBoard + JSON) for training curves.
- Checkpoints: Flax params + config + git commit hash + env/version info.
- Results: parquet tables keyed by `run_id`: `episodes`, `falls`, `probes`, `patching`, `diagnosis`.

## Training stack open item

Brax PPO is feed-forward. For the **GRU**, options: (a) implement recurrent PPO in JAX ourselves,
(b) use a PyTorch recurrent PPO (e.g. rsl_rl) via Playground's torch wrapper (`RSLRLBraxWrapper` in
`mujoco_playground/_src/wrapper_torch.py` — exists; Playground's rsl_rl config uses γ = 0.99), (c) another JAX library with recurrent PPO. Decide before M5; see 06.
