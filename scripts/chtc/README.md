# CHTC

GPU jobs run in an Apptainer image that holds the pinned dependencies and the robot model files;
each job ships the project code (a committed snapshot) alongside it.

| File | What it is |
|---|---|
| `drdiag.def` | Image definition: python 3.12 + `requirements.txt` (exact pins + hashes from `uv.lock`) + Menagerie |
| `requirements.txt` | Generated from `uv.lock`; never edit by hand (see "When dependencies change") |
| `build.sub` | Interactive build job for the image |
| `package_code.sh` | Packs the committed `src/`, `scripts/`, `configs/` + commit hash into `drdiag_code.tar.gz` |
| `run.sh` | Job wrapper: unpacks the code, logs the GPU, runs a script |
| `m2_determinism.sub` | The M2 determinism checks on one GPU |
| `train.sub` | Train a config (`CONFIG=`, `SEEDS=`, default 0–2), one GPU job each; resumable |
| `fixes.sub` | Fix experiments A + B (06 Q40): one evaluation per line of `fixes_jobs.txt` (z offset, fixed command) |
| `train_eval.sub` | Fix experiment C (06 Q40): train a config then evaluate it, one job per line of `train_eval_jobs.txt` |
| `supervisor.sub` | Closed-loop command supervisor (06 Q41): always-fast / always-slow / supervised per RMA student |
| `eval.sub` | Evaluation sweep + fall collection, one job per run in `RUNS` (default: the three RMA teachers) |
| `motor_checks.sub` | Motor-strength calibration (`motor_env_checks.py`) for one trained run |
| `m4.sub` | The whole M4 chain per run (`scripts/m4_pipeline.py`): falls, probes, decodability, patching, diagnosis along both directions, summary |
| `rma.sub` | RMA per seed (`scripts/rma_pipeline.py`): adaptation module from a trained teacher, M4 on the student, teacher check on that seed's MLP falls |

Replace `<netid>` below with your NetID (set `NETID` in the submit files, or pass `NETID=<netid>` to
`condor_submit`). CHTC's own guides (GPU jobs, Apptainer, `/staging`) are the
reference if anything here disagrees with them.

## One-time: build the image (~20–30 min)

On the submit node:

```bash
git clone https://github.com/CS839RL/misjudge-or-misrespond.git
cd misjudge-or-misrespond/scripts/chtc
condor_submit -i build.sub
```

When the interactive job starts:

```bash
apptainer build drdiag_v1.sif drdiag.def
apptainer test drdiag_v1.sif          # prints jax 0.9.2, brax 0.14.2, mujoco 3.6.0
mv drdiag_v1.sif /staging/<n>/<netid>/     # <n> = first letter of your NetID, e.g. /staging/s/smith/
exit
```

CHTC's staging layout is `/staging/<first letter>/<netid>/`; the submit files build that path from
`NETID` (override with `IMAGE_URL=osdf:///chtc/staging/...` if yours differs). If you don't have a staging directory yet, request one from CHTC (the image is several GB,
too large for home).

## Pick the GPU model for diagnosis

```bash
condor_status -compact -constraint 'TotalGpus > 0' -af CUDADeviceName | sort | uniq -c
```

All fall collection and replay must run on one model (CLAUDE.md §7). Once the team picks it, uncomment
`GPU_MODEL` in the submit files with the name exactly as printed.

## M2 determinism checks

From the repo root on the submit node, with the latest code pulled:

```bash
# set NETID in scripts/chtc/m2_determinism.sub first
scripts/chtc/package_code.sh
mkdir -p logs out
condor_submit scripts/chtc/m2_determinism.sub                    # random-init H = 15 policy
```

Optionally also with the trained M0 policy: copy just `config.json` and `params.pkl` from
`MyDrive/drdiag_runs/m0_stock_go1/` into `runs/m0_stock_go1/` on the submit node (not `checkpoints/`), then

```bash
condor_submit scripts/chtc/m2_determinism.sub RUN=m0_stock_go1
```

Watch with `condor_q`. Each job takes ~15–25 min, mostly compilation. Results land in `out/*.json`;
the GPU, driver and any errors are in `logs/m2_<cluster>.{out,err}`. `all_ok: true` in the JSON means
every check passed.

## Train (M3)

Set `NETID` in `scripts/chtc/train.sub`, then from the repo root:

```bash
git pull                                   # the branch / commit you want to run
scripts/chtc/package_code.sh               # refuses uncommitted changes
mkdir -p logs out
condor_submit scripts/chtc/train.sub CONFIG=m3_friction_h1      # 3 jobs: seeds 0, 1, 2 (~1 h each)
condor_submit scripts/chtc/train.sub CONFIG=m3_friction_h15     # 3 jobs, 1B steps (a few hours each)
```

Runs come back as `out/<config>_s<seed>/`. Follow training with `tail -n 3 out/<run>/progress.jsonl` once a
job has been evicted or finished (output only comes back then), or `tail logs/train_<run>_*.out`
while it runs. If a job dies or is evicted, resubmit with `RESUME=1`: the run dir is sent back in and
training continues from its newest checkpoint (to resume only some seeds, edit the `queue` line).

## Evaluate + collect falls (M3)

```bash
condor_submit scripts/chtc/eval.sub NETID=<netid> RUNS=m3_friction_h1_s0
```

Results come back as `out/<run>_eval/`: `summary.json` (fall rate per friction value and region, INVALID
count), `episodes.parquet`, `falls.parquet`, `states/`. The job exits with code 1 if any saved fall did
not replay. For falls that will be diagnosed, set `GPU_MODEL` first, so every fall is collected and later
replayed on the same GPU model.

## M4: probes, patching, per-fall diagnosis (one job per run)

Each job runs `scripts/m4_pipeline.py` on one trained run: fall collection, probes, decodability, set-reading
patches (probe and mean-difference directions, 20 controls), the per-fall diagnosis along both directions
(10 controls, Δ 0.5 / 1 s), and `summary.txt`. Falls are collected and replayed inside the same job, so on the
same GPU model (`GPU_MODEL`, default `NVIDIA A100-SXM4-80GB`, as the motor diagnosis). ~1–2 h per run.

```bash
# each run's config.json + params.pkl in out/<RUN>/ (from training here, or copied from Google Drive)
git pull && scripts/chtc/package_code.sh
mkdir -p logs out
condor_submit scripts/chtc/m4.sub NETID=<netid>                          # the six friction pilots
condor_submit scripts/chtc/m4.sub NETID=<netid> RUNS=m3_friction_h15_s0   # just one
condor_q                                                                  # watch
tail -f logs/m4_m3_friction_h15_s0_*.out     # progress (=== step lines; streamed while running)
condor_tail -f <job id>                      # same, for a job submitted without stream_output
condor_submit scripts/chtc/m4.sub NETID=<netid> RUNS=<run> RESUME=1       # after an eviction: finished steps are skipped
```

Results: `out/<RUN>_m4/summary.txt` per run. The pooled test over seeds needs the result tables (no GPU):
copy them to the Mac without the fall States and activations, then

```bash
rsync -av --exclude states --exclude activations.npz <netid>@<submit host>:<repo>/out/'*_m4' chtc_results/
uv run python scripts/m4_summary.py chtc_results/*_m4 --write chtc_results/summary_all.txt
uv run python scripts/m4_summary.py chtc_results/*_m4 --md chtc_results/summary_all.md        # readable report
```

## RMA for friction (06 Q38)

Three stages, each a separate submit (the later ones need the earlier outputs in `out/`):

```bash
git pull && scripts/chtc/package_code.sh && mkdir -p logs out
# 1. teachers (MLP on [newest frame, true μ]; 300M steps, ~20–30 min each)
condor_submit scripts/chtc/train.sub NETID=<netid> CONFIG=rma_friction_teacher            # -> out/rma_friction_teacher_s{0,1,2}/
# 2. when the teachers are done: adaptation + M4 on the student + teacher check on the seed's MLP falls
#    (needs out/m3_friction_h15_s<k>/, _m4/ and out/m3_friction_h1_s<k>/, _m4/ from m4.sub; ~1.5 h per seed)
condor_submit scripts/chtc/rma.sub NETID=<netid>                                          # -> out/rma_friction_s{0,1,2}/
condor_submit scripts/chtc/rma.sub NETID=<netid> SEEDS=0 NO_MLP_CHECK=1                   # without the teacher check
# more MLP seeds (5 per cell): train, then m4.sub on them
condor_submit scripts/chtc/train.sub NETID=<netid> CONFIG=m3_friction_h15 "SEEDS=3, 4"   # 2B steps, ~2–3 h each
condor_submit scripts/chtc/train.sub NETID=<netid> CONFIG=m3_friction_h1 "SEEDS=3, 4"
condor_submit scripts/chtc/m4.sub NETID=<netid> "RUNS=m3_friction_h15_s3, m3_friction_h15_s4, m3_friction_h1_s3, m3_friction_h1_s4"
```

Results: `out/rma_friction_s<k>/student_m4/` (an M4 result dir like the MLP ones) and
`out/rma_friction_s<k>/teacher_check/<mlp run>.parquet`. On the Mac:

```bash
rsync -av --exclude states --exclude activations.npz "<netid>@<submit host>:<repo>/out/rma_friction_s*" chtc_results/
uv run python scripts/m4_summary.py chtc_results/*_m4 chtc_results/rma_friction_s*/student_m4 \
    --md chtc_results/summary_rma.md --teacher_checks chtc_results/rma_friction_s*/teacher_check/*.parquet
```

## RMA for payload and motor strength (06 Q39)

Same three stages; the student's patch / decode settings come from the teacher config's `"m4"` section.
The MLP runs are on their owners' accounts, so the teacher check is skipped (`NO_MLP_CHECK=1`).

```bash
git pull && scripts/chtc/package_code.sh && mkdir -p logs out
# 1. teachers (300M steps, ~30 min each)
condor_submit scripts/chtc/train.sub NETID=<netid> CONFIG=rma_payload_teacher             # -> out/rma_payload_teacher_s{0,1,2}/
condor_submit scripts/chtc/train.sub NETID=<netid> CONFIG=rma_motor_teacher               # -> out/rma_motor_teacher_s{0,1,2}/
# 2. when a property's teachers are done: teacher evals (episode fall rates) + adaptation and M4 on the student
condor_submit scripts/chtc/eval.sub NETID=<netid> "RUNS=rma_payload_teacher_s0, rma_payload_teacher_s1, rma_payload_teacher_s2"
condor_submit scripts/chtc/rma.sub NETID=<netid> TEACHER=rma_payload_teacher OUTNAME=rma_payload NO_MLP_CHECK=1
condor_submit scripts/chtc/eval.sub NETID=<netid> "RUNS=rma_motor_teacher_s0, rma_motor_teacher_s1, rma_motor_teacher_s2"
condor_submit scripts/chtc/rma.sub NETID=<netid> TEACHER=rma_motor_teacher OUTNAME=rma_motor NO_MLP_CHECK=1
```

Results: `out/rma_{payload,motor}_teacher_s<k>_eval/` and `out/rma_{payload,motor}_s<k>/student_m4/`.

## Fix experiments (06 Q40)

```bash
git pull && scripts/chtc/package_code.sh && mkdir -p logs out
condor_submit scripts/chtc/fixes.sub NETID=<netid>        # 48 evals: z offset (A), command 1.0 vs 0.5 m/s (B) -> out/fixes/<NAME>/
condor_submit scripts/chtc/train_eval.sub NETID=<netid>   # 12 jobs: rho_rare = 1 teachers + H = 1 MLP, train then eval (C)
```

Results: `out/fixes/` and `out/*_rho1_s<k>_eval/`.

## When dependencies change

```bash
uv export --extra cuda --no-dev --no-emit-project --format requirements-txt -o scripts/chtc/requirements.txt
```

Then build `drdiag_v2.sif` (and so on) and update `IMAGE` in the submit files. `tests/test_chtc_files.py`
fails if `requirements.txt` and the installed pins disagree. Saved States only replay under the versions
they were saved with (`drdiag.envs.state_io`), so keep old images until their results are final.

## Limits to keep in mind

Shared GPU Lab: `short` jobs ≤ 12 h, `medium` ≤ 24 h; no `condor_ssh_to_job` on GPU machines;
interactive GPU jobs ≤ 4 h. Training must checkpoint and resume (M3).
