"""Train an RMA student from a trained teacher (drdiag.policies.rma; docs/06 Q38).

The adaptation module maps the actor history obs["state"] (normalized with the teacher's
normalizer) to ẑ, an estimate of the hidden property in raw units, by regression on the true value.
Data come from the training distribution (the run's own sampler, auto-reset, random commands, as in
PPO training). Iteration 0 rolls out the teacher; later iterations roll out the current student
(DAgger, as in RMA), so the module learns on the states its own estimates lead to. The teacher's
weights are frozen; only the adaptation module trains.

    python scripts/rma_adapt.py --teacher_dir out/rma_friction_teacher_s0 --out_dir out/rma_friction_student_s0
    python scripts/rma_adapt.py --teacher_dir runs/tiny_rma_teacher --out_dir runs/tiny_rma_student --tiny

Writes a normal run dir (config.json + params.pkl), so every M3/M4 script runs on the student:
config.json's run_cfg is the teacher's with network_factory.policy_kind = "rma_student" and
run_name "<teacher run_name minus _teacher>_student"; "rma_adapt" records the settings and, per
iteration, the regression loss and held-out R² / MAE by region.
"""

import argparse
import functools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
import optax
from brax.io import model as brax_model
from brax.training import networks as brax_networks

from drdiag import provenance
from drdiag.analysis import record as record_mod
from drdiag.envs import friction, property_dr
from drdiag.envs.go1 import PRIV_KEY
from drdiag.envs.samplers import REGIONS, RegionSampler
from drdiag.policies import mlp_history, rma
from drdiag.train import stock


def training_venv(env, run_cfg: dict, episode_length: int):
    dr = run_cfg["domain_randomization"]
    if dr["type"] == "friction_regions":
        return friction.wrap_for_training(env, RegionSampler.from_config(dr), episode_length=episode_length)
    return property_dr.wrap_for_training_from_config(env, dr, episode_length=episode_length)


def make_collector(venv, policy, key: str, num_samples: int, stride: int):
    """Rolls `num_samples * stride` steps; keeps (raw history, value) every `stride` steps."""

    @jax.jit
    def run(state):
        def sample(s, _):
            rec = {"x": s.obs["state"], "y": s.info[key]}

            def one(s, _):
                a, _ = policy(s.obs, jax.random.PRNGKey(0))
                return venv.step(s, a), None

            s, _ = jax.lax.scan(one, s, None, length=stride)
            return s, rec

        return jax.lax.scan(sample, state, None, length=num_samples)

    return run


def r2(y, p) -> float:
    return float(1 - np.sum((y - p) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--iters", type=int, default=6, help="iteration 0: teacher acts; then the student (DAgger)")
    p.add_argument("--envs", type=int, default=2048)
    p.add_argument("--samples", type=int, default=100, help="samples per env per iteration")
    p.add_argument("--stride", type=int, default=4, help="control steps between samples")
    p.add_argument("--updates", type=int, default=3000, help="Adam steps per iteration")
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--buffer", type=int, default=1_500_000, help="max rows kept (oldest dropped)")
    p.add_argument("--adapt", default="256,128", help="adaptation module hidden sizes")
    p.add_argument("--episode_length", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tiny", action="store_true", help="CPU plumbing check")
    args = p.parse_args()
    if args.tiny:
        args.iters, args.envs, args.samples, args.stride, args.updates, args.batch = 2, 16, 10, 2, 20, 64

    t0 = time.monotonic()
    teacher_dir, out = Path(args.teacher_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env, t_networks, t_params, t_record = stock.load_networks(teacher_dir)
    run_cfg = json.loads(json.dumps(t_record["run_cfg"]))
    nf = run_cfg["ppo_overrides"]["network_factory"]
    if nf.get("policy_kind") != "rma_teacher":
        raise SystemExit(f"{teacher_dir} is not an RMA teacher (policy_kind {nf.get('policy_kind')!r})")
    adapt_sizes = [int(x) for x in args.adapt.split(",") if x]
    nf.update(policy_kind="rma_student", adapt_hidden_layer_sizes=adapt_sizes)
    run_cfg["run_name"] = run_cfg["run_name"].removesuffix("_teacher") + "_student"
    run_cfg["purpose"] = f"RMA student of {t_record['run_cfg']['run_name']} (scripts/rma_adapt.py). " + run_cfg.get("purpose", "")
    env_cfg, ppo_cfg = stock.resolve_configs(run_cfg)
    s_networks = stock.make_networks(env, ppo_cfg)
    s_net = s_networks.policy_network

    prop = record_mod.property_eval(run_cfg, env)
    key_name = prop.key
    venv = training_venv(env, run_cfg, args.episode_length)
    normalizer = t_params[0]
    hist_norm = brax_networks.normalizer_select(normalizer, "state")
    mu_norm = brax_networks.normalizer_select(normalizer, PRIV_KEY)

    rng = jax.random.PRNGKey(args.seed)
    rng, k_init, k_env = jax.random.split(rng, 3)
    adapt = {"params": s_net.init(k_init)["params"]["adapt"]}
    module = rma.AdaptationModule(tuple(adapt_sizes))

    def predict(ap, x_raw):
        x = (x_raw - hist_norm.mean) / hist_norm.std  # = running_statistics.normalize (no clipping)
        return module.apply(ap, x)[0][..., 0]

    opt = optax.adam(args.lr)
    opt_state = opt.init(adapt)

    @jax.jit
    def update(ap, os, x, y):
        loss, g = jax.value_and_grad(lambda a: jp.mean((predict(a, x) - y) ** 2))(ap)
        upd, os = opt.update(g, os, ap)
        return optax.apply_updates(ap, upd), os, loss

    predict_jit = jax.jit(predict)
    teacher_policy = mlp_history.make_inference_fn(t_networks)(t_params, deterministic=True)
    state = jax.jit(venv.reset)(jax.random.split(k_env, args.envs))
    xs, ys, log = [], [], []
    sampler = prop.sampler
    for it in range(args.iters):
        if it == 0:
            policy = teacher_policy
        else:
            sp = (t_params[0], rma.student_params(t_params[1], adapt), t_params[2])
            policy = mlp_history.make_inference_fn(s_networks)(sp, deterministic=True)
        collect = make_collector(venv, policy, key_name, args.samples, args.stride)
        state, rec = collect(state)
        x = np.asarray(rec["x"]).reshape(-1, rec["x"].shape[-1]).astype(np.float32)
        y = np.asarray(rec["y"]).reshape(-1).astype(np.float32)
        env_idx = np.tile(np.arange(args.envs), args.samples)
        held = env_idx % 10 == 0  # held-out envs of this iteration: measures the current module before training
        if it > 0:
            pred = np.asarray(predict_jit(adapt, jp.asarray(x[held])))
            entry = {"iter": it, "acting": "student", "heldout_r2": r2(y[held], pred),
                     "heldout_mae": float(np.mean(np.abs(pred - y[held])))}
            regions = np.array([REGIONS[sampler.region_of(float(v))] for v in y[held]])
            for r in np.unique(regions):
                m = regions == r
                entry[f"mae/{r}"] = float(np.mean(np.abs(pred[m] - y[held][m])))
                entry[f"bias/{r}"] = float(np.mean(pred[m] - y[held][m]))
                entry[f"rows/{r}"] = int(m.sum())
        else:
            entry = {"iter": 0, "acting": "teacher"}
        xs.append(x[~held]), ys.append(y[~held])
        X, Y = np.concatenate(xs), np.concatenate(ys)
        if len(X) > args.buffer:
            X, Y = X[-args.buffer:], Y[-args.buffer:]
            xs, ys = [X], [Y]
        Xd, Yd = jp.asarray(X), jp.asarray(Y)
        losses = []
        for u in range(args.updates):
            rng, kb = jax.random.split(rng)
            idx = jax.random.randint(kb, (min(args.batch, len(Y)),), 0, len(Y))
            adapt, opt_state, loss = update(adapt, opt_state, Xd[idx], Yd[idx])
            if u % max(args.updates // 10, 1) == 0 or u == args.updates - 1:
                losses.append(float(loss))
        entry.update(rows=int(len(Y)), loss_first=losses[0], loss_last=losses[-1],
                     wall_s=round(time.monotonic() - t0, 1))
        log.append(entry)
        print(json.dumps(entry), flush=True)

    s_params = (t_params[0], rma.student_params(t_params[1], adapt), t_params[2])
    brax_model.save_params(str(out / "params.pkl"), s_params)
    record = {
        "run_cfg": run_cfg,
        "env_cfg": env_cfg.to_dict(),
        "ppo_cfg": ppo_cfg.to_dict(),
        "versions": provenance.versions(),
        "git_commit": provenance.git_commit(),
        "devices": [str(d) for d in jax.devices()],
        "teacher": {"run_dir": str(teacher_dir), "git_commit": t_record.get("git_commit"),
                    "final_step": t_record.get("final_step"), "segments": t_record.get("segments")},
        "rma_adapt": {"settings": vars(args), "log": log, "wall_s": round(time.monotonic() - t0, 1)},
    }
    (out / "config.json").write_text(json.dumps(record, indent=2, default=str))
    print(f"wrote {out}/params.pkl, config.json ({time.monotonic() - t0:.0f} s)")


if __name__ == "__main__":
    main()
