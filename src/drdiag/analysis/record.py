"""Activation datasets for probing (docs/03 §4).

`record_activations` rolls a policy out at fixed values of its run's hidden property (payload,
friction, ...) and keeps, every `stride` control steps, the observation the policy saw and the
activation of every layer it computed. Rows are kept only while the robot is still up (before its
first fall) and after a settle time, so the dataset describes walking, not falling.

The property is whatever the run randomizes (`property_eval`): the value lives in
`state.info[key]`, environments are reset at explicit values with `reset_at`, and regions come from
the run's sampler. Probes and patching never need to know which property it is.

    ds = record_activations(networks, params, run_cfg, env, values=[0, 5, 10], envs_per_value=32)
    ds.acts["h1"]          (rows, 256)
    ds.meta                DataFrame: episode, value, region, step, time_s
    ds.obs                 raw obs["state"] rows, for control networks (`control_activations`)

Episodes are the unit of independence: probe splits must group by `meta.episode` (CLAUDE.md §7).
"""

import dataclasses
import json
from pathlib import Path
from typing import Sequence

import jax
import jax.numpy as jp
import numpy as np
import pandas as pd

from drdiag.envs import friction, go1, property_dr
from drdiag.envs.samplers import REGIONS, RegionSampler
from drdiag.policies import mlp_history


@dataclasses.dataclass(frozen=True)
class PropertyEval:
    """How to evaluate a run at chosen values of its randomized property."""

    name: str  # "payload", "friction"
    key: str  # state.info key holding the value
    unit: str
    sampler: RegionSampler  # the run's training distribution (for regions)
    venv: object  # batched env with reset_at(keys, values) and step(state, action); no auto-reset

    def region(self, value: float) -> str:
        return REGIONS[self.sampler.region_of(float(value))]


def property_eval(run_cfg: dict, env) -> PropertyEval:
    """PropertyEval for a run config's "domain_randomization" section; `env` is the run's single env."""
    dr = run_cfg.get("domain_randomization")
    if not isinstance(dr, dict):
        raise ValueError(f"run randomizes no single property (domain_randomization = {dr!r})")
    sampler = RegionSampler.from_config(dr)
    if dr["type"] == "friction_regions":
        return PropertyEval("friction", friction.MU_KEY, "", sampler, friction.FrictionVmapWrapper(env, sampler))
    spec = property_dr.spec_for(dr, env.mj_model)
    return PropertyEval(spec.name, spec.key, spec.unit, sampler, property_dr.PropertyVmapWrapper(env, sampler, spec))


def default_values(sampler: RegionSampler, n_common: int = 11) -> list[float]:
    """An evaluation grid: evenly spaced over the training range, plus the hole and rare-band
    centres, plus two values beyond each end of the range that stays physical (>= 0)."""
    lo, hi = sampler.low, sampler.high
    span = hi - lo
    vals = set(np.round(np.linspace(lo, hi, n_common), 6).tolist())
    for band in (sampler.hole, sampler.rare):
        if band is not None:
            vals.add(round((band[0] + band[1]) / 2, 6))
    for f in (0.15, 0.3):
        vals.add(round(hi + f * span, 6))
        if lo - f * span >= 0:
            vals.add(round(lo - f * span, 6))
    return sorted(vals)


@dataclasses.dataclass
class ActivationDataset:
    acts: dict[str, np.ndarray]  # layer -> (rows, d), float32
    obs: np.ndarray  # (rows, obs_dim) raw policy observation (obs["state"])
    meta: pd.DataFrame  # episode, value, region, step, time_s
    info: dict  # property name/key/unit, run info, recording settings

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(self.acts)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"acts__{k}": v for k, v in self.acts.items()}
        arrays["obs"] = self.obs
        for col in self.meta.columns:
            values = self.meta[col].to_numpy()
            arrays[f"meta__{col}"] = values if values.dtype != object else values.astype(str)
        np.savez_compressed(path, info=np.array(json.dumps(self.info)), **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ActivationDataset":
        with np.load(path, allow_pickle=False) as z:
            acts = {k[len("acts__") :]: z[k] for k in z.files if k.startswith("acts__")}
            meta = pd.DataFrame({k[len("meta__") :]: z[k] for k in z.files if k.startswith("meta__")})
            return cls(acts=acts, obs=z["obs"], meta=meta, info=json.loads(str(z["info"])))


def _make_recorder(venv, policy, num_samples: int, stride: int):
    @jax.jit
    def run(state):
        def sample(carry, _):
            s, fallen = carry
            action, extras = policy(s.obs, jax.random.PRNGKey(0))  # deterministic: key unused
            rec = {"obs": s.obs["state"], "alive": ~fallen, "acts": extras["activations"]}
            s = venv.step(s, action)
            fallen = fallen | s.done.astype(bool)

            def plain(c, _):
                s, fallen = c
                a, _ = policy(s.obs, jax.random.PRNGKey(0))
                s = venv.step(s, a)
                return (s, fallen | s.done.astype(bool)), None

            (s, fallen), _ = jax.lax.scan(plain, (s, fallen), None, length=stride - 1)
            return (s, fallen), rec

        fallen0 = jp.zeros(state.done.shape, dtype=bool)
        (_, fallen), recs = jax.lax.scan(sample, (state, fallen0), None, length=num_samples)
        return recs, fallen

    return run


def record_activations(
    networks,
    params,
    run_cfg: dict,
    env,
    values: Sequence[float],
    envs_per_value: int = 32,
    seconds: float = 10.0,
    stride: int = 5,
    settle_s: float = 1.0,
    commands: str = "random",
    vx: float = 1.0,
    layers: Sequence[str] | None = None,
    seed: int = 0,
) -> ActivationDataset:
    """Roll the policy out at each value and collect (obs, activations) every `stride` steps.

    commands: "random" (the env samples and resamples commands, as in training) or "fixed" (vx).
    Episode ids are unique across values: value index * envs_per_value + env index.
    """
    if stride < 1:
        raise ValueError("stride must be >= 1")
    prop = property_eval(run_cfg, env)
    policy = mlp_history.make_inference_fn(networks)(params, deterministic=True)
    all_layers = networks.policy_network.layers
    keep = tuple(layers) if layers is not None else all_layers
    unknown = set(keep) - set(all_layers)
    if unknown:
        raise ValueError(f"unknown layers {sorted(unknown)}; policy layers are {all_layers}")

    dt = env.dt
    num_samples = int(round(seconds / dt)) // stride
    if num_samples < 1:
        raise ValueError("seconds too short for one sample at this stride")
    recorder = _make_recorder(prop.venv, policy, num_samples, stride)
    reset_at = jax.jit(prop.venv.reset_at)

    acts = {k: [] for k in keep}
    obs, meta = [], []
    steps = np.arange(num_samples) * stride  # control step at which each sample's obs was seen
    for i, value in enumerate(values):
        keys = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), i), envs_per_value)
        state = reset_at(keys, jp.full((envs_per_value,), float(value), dtype=jp.float32))
        if commands == "fixed":
            state = go1.set_fixed_command(state, vx)
        elif commands != "random":
            raise ValueError(f"commands must be 'random' or 'fixed', got {commands!r}")
        recs, _ = recorder(state)
        recs = jax.tree_util.tree_map(np.asarray, recs)
        mask = recs["alive"] & (steps[:, None] * dt >= settle_s)  # (samples, envs)
        t_idx, e_idx = np.nonzero(mask)
        for k in keep:
            acts[k].append(recs["acts"][k][t_idx, e_idx].astype(np.float32))
        obs.append(recs["obs"][t_idx, e_idx].astype(np.float32))
        meta.append(
            pd.DataFrame(
                {
                    "episode": i * envs_per_value + e_idx,
                    "value": np.full(t_idx.shape, float(value), dtype=np.float64),
                    "region": prop.region(value),
                    "step": steps[t_idx],
                    "time_s": steps[t_idx] * dt,
                }
            )
        )

    info = {
        "property": prop.name,
        "key": prop.key,
        "unit": prop.unit,
        "run_name": run_cfg.get("run_name"),
        "values": [float(v) for v in values],
        "envs_per_value": envs_per_value,
        "seconds": seconds,
        "stride": stride,
        "settle_s": settle_s,
        "commands": commands,
        "vx": vx if commands == "fixed" else None,
        "seed": seed,
        "sampler": dataclasses.asdict(prop.sampler),
        "device": str(jax.devices()[0]),
    }
    return ActivationDataset(
        acts={k: np.concatenate(v) for k, v in acts.items()},
        obs=np.concatenate(obs),
        meta=pd.concat(meta, ignore_index=True),
        info=json.loads(json.dumps(info)),  # JSON-normal form, so it round-trips through save/load
    )


def control_activations(networks, params, obs: np.ndarray, seed: int = 1, batch: int = 65536) -> dict[str, np.ndarray]:
    """Activations of a randomly initialized policy of the same architecture on the same
    observations, using the trained run's observation normalizer (docs/03 §4 control (a))."""
    random_policy = networks.policy_network.init(jax.random.PRNGKey(seed))
    obs_key = networks.policy_network.obs_key
    apply = jax.jit(
        lambda o: networks.policy_network.apply_with_activations(params[0], random_policy, {obs_key: o})[1]
    )
    out = {}
    for start in range(0, len(obs), batch):
        part = apply(jp.asarray(obs[start : start + batch]))
        for k, v in part.items():
            out.setdefault(k, []).append(np.asarray(v, dtype=np.float32))
    return {k: np.concatenate(v) for k, v in out.items()}
