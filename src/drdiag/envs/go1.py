"""The Go1 env as every run uses it: stock Playground joystick env + our fall rule + actor obs.

`make_env(env_cfg, run_cfg)` is the single place training, evaluation and replay build the env
from, so all three see the same observations and the same fall definition. With no "obs" / "fall"
sections in the run config it is exactly the stock env (tested), which keeps M0 runs reproducible.

    "obs":  {"strip_linvel": true, "history_len": 15}
    "fall": {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60}   # or "stock"

Domain randomization is applied on top, by the vectorizing wrapper (drdiag.envs.friction).
"""

import math

import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground import wrapper
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import joystick

TASKS = {"Go1JoystickFlatTerrain": "flat_terrain"}
LINVEL = slice(0, 3)  # local base linear velocity in the stock 48-d actor obs (CLAUDE.md §8)


class Go1Joystick(joystick.Joystick):
    """Stock Go1 joystick env with a configurable fall rule (docs/06 Q17).

    Overriding `_get_termination` (rather than editing `done` afterwards) keeps the env's own
    termination penalty consistent with the rule.
    """

    def __init__(self, task: str, config: config_dict.ConfigDict, fall_cfg: dict | None = None):
        super().__init__(task=task, config=config)
        fall_cfg = fall_cfg or {"rule": "stock"}
        self._fall_rule = fall_cfg["rule"]
        if self._fall_rule == "height_tilt":
            self._min_trunk_height = float(fall_cfg["min_trunk_height"])
            self._cos_max_tilt = math.cos(math.radians(float(fall_cfg["max_tilt_deg"])))
        elif self._fall_rule != "stock":
            raise ValueError(f"unknown fall rule: {self._fall_rule}")

    def trunk_height(self, data: mjx.Data) -> jax.Array:
        return data.qpos[2]  # free-joint z of the trunk; the flat floor is at z = 0

    def tilt_deg(self, data: mjx.Data) -> jax.Array:
        cos_tilt = jp.clip(self.get_upvector(data)[-1], -1.0, 1.0)
        return jp.degrees(jp.arccos(cos_tilt))

    def _get_termination(self, data: mjx.Data) -> jax.Array:
        upside_down = self.get_upvector(data)[-1] < 0.0  # the stock rule
        if self._fall_rule == "stock":
            return upside_down
        too_low = self.trunk_height(data) < self._min_trunk_height
        too_tilted = self.get_upvector(data)[-1] < self._cos_max_tilt
        return upside_down | too_low | too_tilted


class ActorObsWrapper(wrapper.Wrapper):
    """Single-env wrapper: actor obs without base linear velocity, stacked over the last H steps.

    obs["state"] becomes H frames of 45 (or 48) values, oldest first, newest last. At reset every
    slot holds the first frame. The history lives in the obs itself, not in `info`, because the
    auto-reset restores the cached first obs but keeps `info` (CLAUDE.md §8). The critic's
    obs["privileged_state"] is unchanged.
    """

    def __init__(self, env, history_len: int = 1, strip_linvel: bool = True):
        super().__init__(env)
        if history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {history_len}")
        self._h = history_len
        self._strip = strip_linvel

    def _frame(self, state_obs: jax.Array) -> jax.Array:
        return state_obs[LINVEL.stop :] if self._strip else state_obs

    def reset(self, rng: jax.Array) -> mjx_env.State:
        state = self.env.reset(rng)
        obs = dict(state.obs)
        obs["state"] = jp.tile(self._frame(state.obs["state"]), self._h)
        return state.replace(obs=obs)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        history = state.obs["state"]
        state = self.env.step(state, action)
        frame = self._frame(state.obs["state"])
        obs = dict(state.obs)
        obs["state"] = jp.concatenate([history[frame.shape[0] :], frame])
        return state.replace(obs=obs)

    @property
    def observation_size(self):
        obs = jax.eval_shape(self.reset, jax.random.PRNGKey(0)).obs
        return jax.tree_util.tree_map(lambda x: x.shape, obs)


def make_env(env_name: str, env_cfg: config_dict.ConfigDict, run_cfg: dict):
    """Single (unbatched) env for this run; vectorize it with drdiag.envs.friction or jax.vmap."""
    if env_name not in TASKS:
        raise ValueError(f"make_env supports {sorted(TASKS)}, got {env_name}")
    mjx_env.ensure_menagerie_exists()
    env = Go1Joystick(TASKS[env_name], env_cfg, run_cfg.get("fall"))
    obs_cfg = run_cfg.get("obs")
    if obs_cfg is not None:
        env = ActorObsWrapper(env, history_len=obs_cfg["history_len"], strip_linvel=obs_cfg["strip_linvel"])
    return env


def set_fixed_command(state: mjx_env.State, vx: float) -> mjx_env.State:
    """Batched: hold a constant forward-velocity command (the env otherwise resamples it)."""
    n = state.done.shape[0]
    info = dict(state.info)
    info["command"] = jp.tile(jp.array([vx, 0.0, 0.0]), (n, 1))
    info["steps_until_next_cmd"] = jp.full((n,), 10**8, dtype=jp.int32)
    return state.replace(info=info)
