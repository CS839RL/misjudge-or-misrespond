# Misjudge or Misrespond?

**Why do domain-randomized walking robots fall?** Course project for Advanced Topics in Reinforcement
Learning, Fall 2026, UW–Madison. Team: Amogh Dixit (friction), Himil Vasava (payload), Shivam Mittal
(motor strength).

- Final report: [`report/main.pdf`](report/main.pdf) (source `report/main.tex`, figures from `scripts/report_figures.py`)
- Design and decisions: [`CLAUDE.md`](CLAUDE.md) and [`docs/`](docs/) (every experiment and result is logged in
  [`docs/06_open_questions.md`](docs/06_open_questions.md))
- What's done: [`progress.md`](progress.md)

## Problem

A walking policy trained with domain randomization never observes properties such as ground friction,
payload mass or motor strength. It has to infer them from its own sensor history. When it falls, there are
two possible causes:

- **Misjudgment:** the policy's internal estimate of the hidden property is wrong.
- **Misresponse:** the estimate is right, but the action that follows is wrong.

The two call for different fixes (correct the estimate vs. change what the robot is asked to do or how it
acts). The common remedy, widening the randomization range and retraining, does not tell them apart.
**Question:** for falls on rare or unseen physics, which of the two is it, and does the answer tell us how
to fix the policy without retraining?

## Approach

- **Setup.** Unitree Go1, MuJoCo Playground (JAX/MJX) `Go1JoystickFlatTerrain`, Brax PPO. The policy sees 45
  proprioceptive numbers per step (base velocity removed), stacked over H = 1 or 15 steps. Each policy
  randomizes exactly one property every episode, with a common region, an under-sampled rare band, a hole
  that is never sampled, and test values beyond the training range:

  | Property | Trained | Rare band | Hole | Beyond (test) |
  |---|---|---|---|---|
  | Friction μ | 0.14–0.8 | 0.14–0.18 | 0.22–0.4 | 0.05–0.12, 1.0 |
  | Payload (kg) | 0–15 | 12–13.5 | 9–11 | 16–20 |
  | Motor strength k | 0.45–1.1 | 0.45–0.5 | 0.6–0.7 | 0.3–0.425, 1.2 |

- **Policies.** MLP with history (512–256–128), and RMA teacher/student: the teacher sees the true value,
  the student estimates it (`z`) from a 15-frame history with an adaptation module trained by DAgger.
  Setting the student's `z` to the true value turns it into the teacher, which makes "would a perfect
  estimate have prevented this fall?" an exact experiment.
- **Diagnosis tools.** Per-layer linear probes against a random-weight network, activation patching
  against random directions, and bit-exact replay of every fall from a saved simulator state (one
  compiled step function with patch slots, deterministic XLA flags; 0 failed replays over all falls).
- **Fixes without retraining.** A cautious estimate (offset on `z`), command limiting (1.0 → 0.5 m/s), and a
  closed-loop **supervisor** that smooths the robot's own estimate and slows down when it crosses a
  per-property threshold.

## Main results

All comparisons are paired by episode (same start state and commands), 3 seeds, A100-80GB GPUs, with
95% bootstrap confidence intervals (n.s. = the interval includes 0). Details in the report and `docs/06` Q38–Q41.

1. **Falls are mostly misresponses.** Giving the policy the exact property value (teacher vs. student):

   | | Rare band: student → teacher | Beyond range: student → teacher |
   |---|---|---|
   | Friction | 7.4% → 6.6% (n.s.) | 65.2% → 61.5% (−3.7 pp) |
   | Motor strength | 5.0% → 4.3% (n.s.) | 50.6% → 47.6% (−3.0 pp) |
   | Payload | 0.9% → 0.8% (n.s.) | 5.2% → 5.7% (n.s.) |

   A perfect estimate removes about 6% of beyond-range falls and makes no significant difference in any
   rare band. The hole never causes more falls than the common region, for any property.
2. **The diagnosis picks the fix.** Command limiting helps every property (beyond-range falls, straight
   walking: friction 54.8% → 42.2%, motor 36.4% → 23.5%). A cautious estimate helps only motor strength, the
   one property whose estimate is clearly wrong just before falls (it overestimates k by 0.07–0.10; beyond
   50.6% → 45.9%), and makes friction and payload worse.
3. **The robot can detect hard conditions itself.** The supervisor, using only the robot's own estimate,
   gets 89% (friction) and 84% (motor) of the benefit of always walking slowly (friction 54.8% → 43.6%,
   motor 36.4% → 25.5%). For motor strength and payload it never slows down in the common region or the
   hole. It slows down more than needed close to its threshold, and it cannot catch falls in the first
   second of an episode, before the estimate settles.
4. **Methodological findings.** The friction MLPs hold no friction estimate at all (no layer beats a
   random-weight network), and per-fall counterfactuals near a fall are non-specific (a random wrong
   estimate avoids a fall about as often as the true value), so population-level paired tests are the
   reliable measure.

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

## Reproducing the report

Training and evaluation ran on the UW CHTC cluster (A100-80GB); the submit files and the exact commands
are in [`scripts/chtc/README.md`](scripts/chtc/README.md). Every step also runs locally with the scripts below
(replace `runs/` paths with yours; drop GPU-sized settings on CPU). For any property, swap `friction` for
`payload` or `motor`.

```bash
# 1. RMA teacher (300M steps) and student (adaptation + probes/patching/diagnosis on the student)
uv run python scripts/train.py --config configs/rma_friction_teacher.json --seed 0 --run_dir runs/rma_friction_teacher_s0
uv run python scripts/rma_pipeline.py --teacher_dir runs/rma_friction_teacher_s0 --out_dir runs/rma_friction_s0
uv run python scripts/m3_eval.py --run_dir runs/rma_friction_teacher_s0 --out_dir runs/rma_friction_teacher_s0_eval

# 2. Fixes without retraining: cautious estimate, fixed command 1.0 vs 0.5 m/s
uv run python scripts/m3_eval.py --run_dir runs/rma_motor_s0/student --out_dir runs/fixes/zoff_motor_s0 --z_offset -0.05
uv run python scripts/m3_eval.py --run_dir runs/rma_friction_s0/student --out_dir runs/fixes/cmd_vx05 --commands fixed --vx 0.5

# 3. Rare band sampled at the common density (evidence for the misresponse label, also the sensitivity result)
uv run python scripts/train_eval.py --config configs/rma_friction_teacher_rho1.json --seed 0 --run_dir runs/rma_friction_teacher_rho1_s0 \
    --eval_dir runs/rma_friction_teacher_rho1_s0_eval

# 4. Closed-loop supervisor: always fast, always slow and supervised over the same episodes
uv run python scripts/supervisor_eval.py --run_dir runs/rma_friction_s0/student --out_dir runs/supervisor/rma_friction_s0

# 5. Figures and report (figures read the CHTC result tables in chtc_results/, which is gitignored;
#    the report compiles with tectonic or on Overleaf)
uv run python scripts/report_figures.py
cd report && tectonic main.tex
```

`scripts/make_fall_video.py` renders the same episode side by side under two forward commands, one that
falls and one that does not (runs on CPU).

## Rules that keep results valid

The full list is in `CLAUDE.md` §8. The two that bite first:

- Always use `impl="jax"` for the env (its default is `"warp"`, which isn't deterministic on
  GPU). `drdiag.train.stock` refuses anything else.
- Every script that collects or replays falls calls `drdiag.xla_flags.set_replay_flags()` before JAX
  starts (deterministic ops, autotuning off), and falls replay only on the device model that collected them.

## Layout

```
src/drdiag/   envs, policies, train, analysis, fixes
configs/      one config per experiment
scripts/      entry points; scripts/chtc/ for cluster jobs
notebooks/    Colab notebooks
tests/        env contract, determinism, samplers, interventions
docs/         proposal, review, methodology, infrastructure, plan, open questions
report/       final report (LaTeX source, figures, PDF)
results/      generated tables (gitignored)
runs/         local run directories (gitignored)
```
