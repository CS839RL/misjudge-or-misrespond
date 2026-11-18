"""Train / reload a Go1 policy with Brax PPO (env built by drdiag.envs.go1).

The policy network is `drdiag.policies.mlp_history` (activations + interventions). It is
bit-identical to Brax's stock network and has the same parameter tree, so runs trained before
M2 with the stock network (e.g. the M0 run) load and behave unchanged.

A run directory holds `config.json` (everything needed to reproduce it), `params.pkl` (final
Brax params: normalizer, policy, value) and `progress.jsonl`. Orbax step checkpoints go in
`checkpoints/` so training can resume (CHTC jobs are time-limited).
"""

import functools
import json
import time
from pathlib import Path
from typing import Any, Callable

import jax
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from ml_collections import config_dict
from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params

from drdiag import provenance
from drdiag.envs import friction, go1, property_dr
from drdiag.envs.samplers import RegionSampler
from drdiag.policies import mlp_history

def resolve_configs(run_cfg: dict) -> tuple[config_dict.ConfigDict, config_dict.ConfigDict]:
    """Stock env + PPO configs with the run's overrides applied."""
    env_cfg = registry.get_default_config(run_cfg["env_name"])
    env_cfg.update_from_flattened_dict(run_cfg.get("env_overrides", {}))
    if env_cfg.impl != "jax":
        raise ValueError("impl must be 'jax' (Warp replays are not known to be deterministic; docs/04)")
    ppo_cfg = locomotion_params.brax_ppo_config(run_cfg["env_name"])
    for key, value in run_cfg.get("ppo_overrides", {}).items():  # top-level keys; may add new ones
        ppo_cfg[key] = value
    return env_cfg, ppo_cfg


def make_networks(env, ppo_cfg: config_dict.ConfigDict) -> ppo_networks.PPONetworks:
    """Same network construction as ppo.train uses internally."""
    normalize = running_statistics.normalize if ppo_cfg.normalize_observations else (lambda x, y: x)
    return mlp_history.make_ppo_networks(
        env.observation_size, env.action_size, preprocess_observations_fn=normalize, **ppo_cfg.network_factory
    )


def train(run_cfg: dict, run_dir: str | Path) -> Path:
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    env_cfg, ppo_cfg = resolve_configs(run_cfg)
    env_name = run_cfg["env_name"]

    record = {
        "run_cfg": run_cfg,
        "env_cfg": env_cfg.to_dict(),
        "ppo_cfg": ppo_cfg.to_dict(),
        "versions": provenance.versions(),
        "git_commit": provenance.git_commit(),
        "devices": [str(d) for d in jax.devices()],
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (run_dir / "config.json").write_text(json.dumps(record, indent=2, default=str))

    env = go1.make_env(env_name, env_cfg, run_cfg)
    eval_env = go1.make_env(env_name, env_cfg, run_cfg)

    params = ppo_cfg.to_dict()
    network_kwargs = params.pop("network_factory")
    num_eval_envs = params.pop("num_eval_envs", 128)
    dr = run_cfg.get("domain_randomization")
    wrap_env_fn = wrapper.wrap_for_brax_training
    if dr == "stock":
        params["randomization_fn"] = registry.get_domain_randomizer(env_name)
    elif isinstance(dr, dict) and dr.get("type") == "friction_regions":
        # Floor friction only, resampled per episode; all other stock DR off (docs/06 Q7, Q18).
        wrap_env_fn = functools.partial(friction.wrap_for_training, sampler=RegionSampler.from_config(dr))
    elif isinstance(dr, dict) and dr.get("type") in property_dr.REGION_TYPES:
        # One property (e.g. payload), resampled per episode; all other stock DR off.
        wrap_env_fn = functools.partial(property_dr.wrap_for_training_from_config, dr_cfg=dr)
    elif dr not in (None, "none"):
        raise ValueError(f"unknown domain_randomization: {dr}")

    progress_path = run_dir / "progress.jsonl"
    t0 = time.monotonic()

    def progress(step: int, metrics: dict[str, Any]) -> None:
        row = {"step": int(step), "wall_s": round(time.monotonic() - t0, 1)}
        row.update({k: float(v) for k, v in metrics.items() if k.startswith("eval/episode_")})
        with progress_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"step {step:>11,}  reward {row.get('eval/episode_reward', float('nan')):8.3f}  ({row['wall_s']} s)")

    make_inference_fn, final_params, _ = ppo.train(
        environment=env,
        eval_env=eval_env,
        wrap_env_fn=wrap_env_fn,
        network_factory=functools.partial(mlp_history.make_ppo_networks, **network_kwargs),
        seed=run_cfg["seed"],
        progress_fn=progress,
        save_checkpoint_path=str(run_dir / "checkpoints"),
        num_eval_envs=num_eval_envs,
        **params,
    )
    del make_inference_fn
    brax_model.save_params(str(run_dir / "params.pkl"), final_params)
    print(f"saved {run_dir / 'params.pkl'}")
    return run_dir


def load_networks(run_dir: str | Path) -> tuple[Any, ppo_networks.PPONetworks, Any, dict]:
    """Returns (env, networks, params, config record) for a trained run. params = (normalizer, policy, value)."""
    run_dir = Path(run_dir)
    record = json.loads((run_dir / "config.json").read_text())
    env_cfg, ppo_cfg = resolve_configs(record["run_cfg"])
    env = go1.make_env(record["run_cfg"]["env_name"], env_cfg, record["run_cfg"])
    networks = make_networks(env, ppo_cfg)
    params = brax_model.load_params(str(run_dir / "params.pkl"))
    return env, networks, params, record


def load_run(run_dir: str | Path) -> tuple[Any, Callable, dict]:
    """Returns (env, deterministic policy, config record) for a trained run.

    policy(obs, key, intervention=None) -> (action, {"activations": ...}) (mlp_history.make_inference_fn).
    """
    env, networks, params, record = load_networks(run_dir)
    policy = mlp_history.make_inference_fn(networks)(params, deterministic=True)
    return env, policy, record
