"""The Go1 env as every run uses it: stock Playground joystick env + our fall rule + actor obs.

`make_env(env_cfg, run_cfg)` is the single place training, evaluation and replay build the env
from, so all three see the same observations and the same fall definition. With no "obs" / "fall"
sections in the run config it is exactly the stock env (tested), which keeps M0 runs reproducible.

    "obs":  {"strip_linvel": true, "history_len": 15}
    "obs":  {"strip_linvel": true, "history_len": 1, "privileged": true}   # teacher: + true property value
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

    privileged_key (MLP teacher policies, docs/03 §6 step 2): one more value after the history, the true
    property value `state.info[privileged_key]`. The value is set by the property wrapper above this
    one, so a fresh reset holds a placeholder 0 until that wrapper writes it (`set_privileged`);
    every step appends the value from `info`. RMA teachers use a separate obs slot instead
    (`PrivilegedObsWrapper`); `privileged_mode` picks one per run.
    """

    def __init__(self, env, history_len: int = 1, strip_linvel: bool = True, privileged_key: str | None = None):
        super().__init__(env)
        if history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {history_len}")
        self._h = history_len
        self._strip = strip_linvel
        self.privileged_key = privileged_key

    def _frame(self, state_obs: jax.Array) -> jax.Array:
        return state_obs[LINVEL.stop :] if self._strip else state_obs

    def reset(self, rng: jax.Array) -> mjx_env.State:
        state = self.env.reset(rng)
        obs = dict(state.obs)
        obs["state"] = jp.tile(self._frame(state.obs["state"]), self._h)
        if self.privileged_key is not None:
            obs["state"] = jp.concatenate([obs["state"], jp.zeros(1, obs["state"].dtype)])
        return state.replace(obs=obs)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        history = state.obs["state"]
        if self.privileged_key is not None:
            history = history[:-1]
        state = self.env.step(state, action)
        frame = self._frame(state.obs["state"])
        obs = dict(state.obs)
        obs["state"] = jp.concatenate([history[frame.shape[0] :], frame])
        if self.privileged_key is not None:
            value = jp.asarray(state.info[self.privileged_key], obs["state"].dtype)
            obs["state"] = jp.concatenate([obs["state"], value[None]])
        return state.replace(obs=obs)

    @property
    def observation_size(self):
        obs = jax.eval_shape(self.reset, jax.random.PRNGKey(0)).obs
        return jax.tree_util.tree_map(lambda x: x.shape, obs)


PRIV_KEY = "mu"  # obs key holding the hidden property's true value (RMA teacher policies)
RMA_POLICY_KINDS = ("rma_teacher", "rma_student")


def privileged_mode(run_cfg: dict) -> str | None:
    """How a run with "obs": {"privileged": true} gets the property's true value, else None.

    "slot": a separate obs[PRIV_KEY] (`PrivilegedObsWrapper`), for RMA runs (network_factory.policy_kind
    "rma_teacher" / "rma_student"; the student's env keeps the slot but its policy never reads it).
    "append": one more value after the actor history (`ActorObsWrapper(privileged_key=...)`), for the
    MLP teachers of the teacher check (docs/03 §6 step 2)."""
    if not (run_cfg.get("obs") or {}).get("privileged"):
        return None
    kind = run_cfg.get("ppo_overrides", {}).get("network_factory", {}).get("policy_kind", "mlp")
    return "slot" if kind in RMA_POLICY_KINDS else "append"


def set_privileged_slot(state: mjx_env.State, value: jax.Array) -> mjx_env.State:
    """Writes the property value into obs[PRIV_KEY] (shape (..., 1)) if the env has that slot (RMA runs).
    Called by the vectorizing DR wrappers wherever they set the value (reset, resample on done)."""
    if not isinstance(state.obs, dict) or PRIV_KEY not in state.obs:
        return state
    obs = dict(state.obs)
    obs[PRIV_KEY] = jp.asarray(value, jp.float32)[..., None]
    return state.replace(obs=obs)


class PrivilegedObsWrapper(wrapper.Wrapper):
    """Single-env wrapper: adds obs[PRIV_KEY] = the run's hidden property value (from
    `state.info[info_key]`, where the DR wrappers keep it), for privileged teacher policies (RMA).

    The actor history obs["state"] is unchanged, so a student policy that must not see the value
    simply never reads obs[PRIV_KEY]. At reset the value is not known yet (the vectorizing DR wrapper
    sets it after the single-env reset), so the slot starts at 0 and the DR wrapper fills it
    (`set_privileged_slot`); after every step it is read from `info`.
    """

    def __init__(self, env, info_key: str):
        super().__init__(env)
        self._key = info_key

    def reset(self, rng: jax.Array) -> mjx_env.State:
        state = self.env.reset(rng)
        obs = dict(state.obs)
        obs[PRIV_KEY] = jp.zeros((1,), jp.float32)
        return state.replace(obs=obs)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        value = state.info[self._key]
        state = self.env.step(state, action)
        obs = dict(state.obs)
        obs[PRIV_KEY] = jp.asarray(state.info.get(self._key, value), jp.float32)[None]
        return state.replace(obs=obs)

    @property
    def observation_size(self):
        obs = jax.eval_shape(self.reset, jax.random.PRNGKey(0)).obs
        return jax.tree_util.tree_map(lambda x: x.shape, obs)


def property_info_key(run_cfg: dict, base_env) -> str:
    """The `state.info` key holding the run's randomized property value."""
    dr = run_cfg.get("domain_randomization")
    if not isinstance(dr, dict):
        raise ValueError("a privileged observation needs a randomized property (domain_randomization)")
    if dr["type"] == "friction_regions":
        from drdiag.envs import friction  # local: friction is built on top of this module's envs

        return friction.MU_KEY
    from drdiag.envs import property_dr

    return property_dr.spec_for(dr, base_env.mj_model).key


def make_env(env_name: str, env_cfg: config_dict.ConfigDict, run_cfg: dict):
    """Single (unbatched) env for this run; vectorize it with drdiag.envs.friction or jax.vmap.

    "obs": {"privileged": true} also gives the policy the property's true value, in the way
    `privileged_mode` picks: obs["mu"] for RMA runs (drdiag.policies.rma), appended to the actor obs
    for the MLP teachers."""
    if env_name not in TASKS:
        raise ValueError(f"make_env supports {sorted(TASKS)}, got {env_name}")
    mjx_env.ensure_menagerie_exists()
    env = Go1Joystick(TASKS[env_name], env_cfg, run_cfg.get("fall"))
    obs_cfg = run_cfg.get("obs")
    if obs_cfg is not None:
        env = ActorObsWrapper(env, history_len=obs_cfg["history_len"], strip_linvel=obs_cfg["strip_linvel"],
                              privileged_key=privileged_key(run_cfg))
        if privileged_mode(run_cfg) == "slot":
            env = PrivilegedObsWrapper(env, property_info_key(run_cfg, env))
    return env


def privileged_key(run_cfg: dict) -> str | None:
    """state.info key an MLP teacher run appends to its actor obs (privileged_mode "append"), else None.

    Only properties randomized through drdiag.envs.property_dr write the value into the obs at reset
    (friction's own wrapper does not yet), so other DR types are refused rather than silently fed 0."""
    if privileged_mode(run_cfg) != "append":
        return None
    from drdiag.envs import property_dr  # local import: property_dr imports go1

    dr = run_cfg.get("domain_randomization")
    dr_type = dr.get("type") if isinstance(dr, dict) else None
    if dr_type not in property_dr.REGION_TYPES:
        raise ValueError(f"privileged obs needs a property_dr randomization {sorted(property_dr.REGION_TYPES)}, "
                         f"got {dr_type!r}")
    return property_dr.REGION_TYPES[dr_type].key


def set_privileged(state: mjx_env.State, value: jax.Array, where: jax.Array | None = None) -> mjx_env.State:
    """Write the true property value into the last slot of obs["state"] (single or batched State), for the
    appended mode. `where` (batched only): write only these envs."""
    obs = dict(state.obs)
    last = obs["state"][..., -1]
    value = jp.asarray(value, obs["state"].dtype)
    obs["state"] = obs["state"].at[..., -1].set(value if where is None else jp.where(where, value, last))
    return state.replace(obs=obs)


def set_fixed_command(state: mjx_env.State, vx: float) -> mjx_env.State:
    """Batched: hold a constant forward-velocity command (the env otherwise resamples it)."""
    n = state.done.shape[0]
    info = dict(state.info)
    info["command"] = jp.tile(jp.array([vx, 0.0, 0.0]), (n, 1))
    info["steps_until_next_cmd"] = jp.full((n,), 10**8, dtype=jp.int32)
    return state.replace(info=info)
