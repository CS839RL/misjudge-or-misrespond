# Misjudge or Misrespond?

Why do domain-randomized walking robots fall? We train Unitree Go1 locomotion policies in
MuJoCo Playground (JAX/MJX) with one randomized physical property (friction, payload mass or
motor strength), then use probes and activation patching to decide, for each fall, whether
the policy **misjudged** the property or **misresponded** to a correct estimate.

Course project for Advanced Topics in Reinforcement Learning, Fall 2026, UW–Madison.
Team: Himil Vasava, Amogh Dixit, Shivam Mittal.

- Design and decisions: [`CLAUDE.md`](CLAUDE.md) and [`docs/`](docs/)
- What's done and what's next: [`progress.md`](progress.md)

## Setup

Python 3.12, all dependencies pinned in `pyproject.toml` and `uv.lock`. Key pins:
`playground==0.2.0` (the last JAX release; `playground` ≥ 1.0 is a different, PyTorch
product with no Go1), `brax==0.14.2`, `jax==0.9.2`, `mujoco==3.6.0`. Don't upgrade these
casually; see `docs/04_infrastructure.md`.

On first use, Playground downloads the robot model files (MuJoCo Menagerie) with `git clone`,
so `git` and network access are needed once per environment.

### Mac / Linux, CPU (development and tests)

1. Install [uv](https://docs.astral.sh/uv/): `brew install uv` or
   `curl -LsSf https://astral.sh/uv/install.sh | sh`.
2. Clone and install (uv fetches Python 3.12 itself if needed):

   ```bash
   git clone https://github.com/CS839RL/misjudge-or-misrespond.git
   cd misjudge-or-misrespond
   uv sync --extra dev
   ```

3. Check the install:

   ```bash
   uv run pytest -m "not slow"   # quick subset, under a minute
   uv run pytest                 # everything, ~6 min on an M1 (mostly compilation)
   ```

### Linux with an NVIDIA GPU

```bash
uv sync --extra cuda --extra dev      # exact versions from uv.lock
# or, without uv:
pip install -e ".[cuda,dev]"
```

### Colab

Open [`notebooks/00_colab_smoke.ipynb`](notebooks/00_colab_smoke.ipynb) on a GPU runtime. One-time
setup: create a fine-grained, read-only GitHub token for this repo (Contents: read) and add it as a
Colab secret named `GITHUB_TOKEN` (key icon in the left sidebar), with notebook access enabled.

`00_colab_smoke.ipynb` clones the repo, installs it, runs the tests on the GPU, trains and evaluates
the stock policy (saving to Google Drive) and renders a video.
[`notebooks/01_m2_determinism.ipynb`](notebooks/01_m2_determinism.ipynb) runs the M2 determinism
checks on the GPU with that policy.
[`notebooks/02_m3_friction.ipynb`](notebooks/02_m3_friction.ipynb) trains a friction pilot policy (resumes after a
disconnect), runs the evaluation sweep and plots fall rate vs friction.

### CHTC

Jobs run in an Apptainer image built once on CHTC, and each job ships the committed code with it.
Steps (build the image, submit, pick the GPU model): [`scripts/chtc/README.md`](scripts/chtc/README.md).

### Windows

Not supported: JAX has no native-Windows CUDA build. Use Colab.

## Common commands

```bash
# Check the installed env against the facts the project relies on
uv run python scripts/inspect_env.py        # -> results/m0_env_inspection.json

# Stock Go1 policy: quick plumbing check on CPU (~1 min) ...
uv run python scripts/m0_train_stock.py --config configs/m0_stock_go1.json --run_dir runs/tiny --tiny
# ... or the full run (GPU only; 200M steps)
uv run python scripts/m0_train_stock.py --config configs/m0_stock_go1.json --run_dir runs/m0_stock_go1

# Same stock network, trained with our friction randomization (common / rare / hole regions)
uv run python scripts/m0_train_stock.py --config configs/m1_friction_stock_net.json --run_dir runs/m1_friction --tiny

# Full M1 env: no base velocity in the actor obs, 15-step history, height/tilt fall rule, friction DR
uv run python scripts/m0_train_stock.py --config configs/m1_friction_h15.json --run_dir runs/m1_h15 --tiny

# Walking check + determinism smoke test -> <run_dir>/m0_eval.json
uv run python scripts/m0_eval_stock.py --run_dir runs/tiny

# Slip vs friction and fall-rule calibration for a trained policy -> <run_dir>/m1_env_checks.json
uv run python scripts/m1_env_checks.py --run_dir runs/m0_stock_go1

# Train any config (seed override, resumable; --tiny = CPU plumbing check)
uv run python scripts/train.py --config configs/m3_friction_h1.json --seed 0 --run_dir runs/m3_friction_h1_s0
uv run python scripts/train.py --config configs/m3_friction_h1.json --seed 0 --run_dir runs/m3_friction_h1_s0 --resume

# Evaluation sweep + fall collection -> <run_dir>/eval/{episodes,falls}.parquet, states/, summary.json
uv run python scripts/m3_eval.py --run_dir runs/m3_friction_h1_s0
uv run python scripts/m3_eval.py --run_dir runs/tiny --values 0.05 0.3 --episodes_per_value 4 --seconds 3  # CPU, ~1 min

# M2 determinism checks (replay twice, no-op intervention, save/load, fall replay) -> JSON; GPU for real
uv run python scripts/m2_determinism.py --run_dir runs/m0_stock_go1
uv run python scripts/m2_determinism.py --config configs/m1_friction_h15.json --envs_per_mu 2 --seconds 2  # CPU, ~2 min

# Payload (trunk mass) DR: MLP, 15-step history, height/tilt fall rule, payload common / rare / hole
uv run python scripts/m0_train_stock.py --config configs/payload_h15.json --run_dir runs/payload_h15 --tiny

# Payload calibration: falls, trunk sag and motor load vs payload -> <run_dir>/payload_env_checks.json
uv run python scripts/payload_env_checks.py --run_dir runs/m0_stock_go1
uv run python scripts/payload_env_checks.py --stand --out results/payload_stand_checks.json  # no policy

# Motor strength k (servo gain and torque limit x k): calibration, then train like friction/payload
uv run python scripts/motor_env_checks.py --run_dir runs/m0_stock_go1 --commands random   # -> <run_dir>/motor_env_checks.json
uv run python scripts/motor_env_checks.py --stand --out results/motor_stand_checks.json   # no policy
uv run python scripts/train.py --config configs/motor_h1.json --seed 0 --run_dir runs/motor_h1_s0

# Probes (H1): activations on a grid over the run's property, ridge probe per layer with controls
uv run python scripts/probe_run.py --run_dir runs/payload_h1_s0     # -> runs/payload_h1_s0/probe/
uv run python scripts/probe_run.py --run_dir runs/payload_h1_s0 --reuse --probe mlp   # nonlinear side experiment

# Patching (H2, step 1): set the probe reading at each layer, compare with random directions
uv run python scripts/patch_run.py --run_dir runs/payload_h1_s0     # -> runs/payload_h1_s0/patch/

# Per-fall diagnosis (needs eval/ falls from this code version and probe/probes.npz) -> <run_dir>/diagnose/
uv run python scripts/m4_diagnose.py --run_dir runs/m3_friction_h15_s0
uv run python scripts/m4_diagnose.py --run_dir runs/m3_friction_h15_s0 --direction meandiff --out_dir runs/m3_friction_h15_s0/diagnose_meandiff
uv run python scripts/decode_check.py --run_dir runs/m3_friction_h15_s0     # is μ decodable at all for μ ≤ 0.45? (06 Q28)
uv run python scripts/m4_pipeline.py --run_dir runs/m3_friction_h15_s0 --out_dir runs/m3_friction_h15_s0_m4   # whole M4 chain (CHTC: scripts/chtc/m4.sub)
uv run python scripts/m4_summary.py runs/*_m4                                # summary, pooled over seeds
uv run python scripts/m4_summary.py runs/*_m4 --md runs/m4_summary.md           # readable Markdown report
# RMA (friction, 06 Q38): teacher -> student -> M4 on the student + teacher check on MLP falls (CHTC: train.sub, rma.sub)
uv run python scripts/train.py --config configs/rma_friction_teacher.json --run_dir runs/rma_friction_teacher_s0
uv run python scripts/rma_pipeline.py --teacher_dir runs/rma_friction_teacher_s0 --out_dir runs/rma_friction_s0 --mlp_runs runs/m3_friction_h15_s0
uv run python scripts/m4_diagnose.py --run_dir runs/tiny --n_random 3 --extra_s 1  # CPU smoke

# Recoverability: privileged teacher (sees the true value) from the same fall States -> <run_dir>/diagnose/teacher.parquet
uv run python scripts/train.py --config configs/payload_teacher.json --run_dir runs/payload_teacher_s0
uv run python scripts/m4_teacher.py --run_dir runs/payload_h15_s0 --teacher_dir runs/payload_teacher_s0

# Variant B + whole-layer patch on the same falls (same device kind as collection) -> labels_full.parquet
uv run python scripts/m4_donor.py --run_dir runs/payload_h15_s1
```

Policies come from `drdiag.policies.mlp_history`: every layer's activations are returned, and an
`intervention` argument patches a layer inside the forward pass (`drdiag.policies.interventions`).

Every run is defined by a config in `configs/` and writes `config.json` (with versions and git
commit), `params.pkl`, `progress.jsonl` and `checkpoints/` into its run directory.

## Rules that keep results valid

The full list is in `CLAUDE.md` §8. The two that bite first:

- Always use `impl="jax"` for the env (its default is `"warp"`, which isn't deterministic on
  GPU). `drdiag.train.stock` refuses anything else.
- On GPU, set `XLA_FLAGS=--xla_gpu_deterministic_ops=true` before JAX starts (the eval script
  does this).

## Layout

```
src/drdiag/   envs, policies, train, analysis, fixes
configs/      one config per experiment
scripts/      entry points; scripts/chtc/ for cluster jobs
notebooks/    Colab notebooks
tests/        env contract, determinism, samplers, interventions
docs/         proposal, review, methodology, infrastructure, plan, open questions
results/      generated tables (gitignored)
runs/         local run directories (gitignored)
```
