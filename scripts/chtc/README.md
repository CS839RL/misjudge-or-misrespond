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

Replace `<netid>` below with your NetID. CHTC's own guides (GPU jobs, Apptainer, `/staging`) are the
reference if anything here disagrees with them.

## One-time: build the image (~20–30 min)

On the submit node:

```bash
git clone https://github.com/fluorspar20/misjudge-or-misrespond.git
cd misjudge-or-misrespond/scripts/chtc
condor_submit -i build.sub
```

When the interactive job starts:

```bash
apptainer build drdiag_v1.sif drdiag.def
apptainer test drdiag_v1.sif          # prints jax 0.9.2, brax 0.14.2, mujoco 3.6.0
mv drdiag_v1.sif /staging/<netid>/
exit
```

If you don't have a `/staging/<netid>/` directory yet, request one from CHTC (the image is several GB,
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
