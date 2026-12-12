"""Per-episode domain randomization of one hidden physical property (docs/03 §1, docs/06 Q18).

The same pattern as `drdiag.envs.friction`, with the property pulled out into a small spec object
so payload and motor strength share one wrapper. `friction.py` is left as it is; friction
could move onto this module later without changing behaviour.

A property spec says how to build the simulator model for one value of the property and where the
value lives in `state.info`:

    spec.name         "payload"
    spec.key          state.info key holding the value for the current episode ("payload_kg")
    spec.unit         for tables and plots ("kg")
    spec.apply(model, value) -> mjx.Model with the property set to `value`

Each env's value lives in `state.info[spec.key]`, not in a batched model held by a wrapper, so a
saved State carries its own value and a replay restores it with the rest of the state.

    PropertyVmapWrapper  replaces Brax's VmapWrapper: per env, builds the model for that env's value,
                         then resets / steps the env with it
    ResampleOnDone       on top of the auto-reset wrapper: where an episode ended (fall or time
                         limit), draws a new value for the next episode

Playground's auto-reset (full_reset=False) restarts an env from its cached first state and does
not reset `info`, so resampling has to happen above it, where the final `done` is visible.
"""

import contextlib
from typing import Callable, Protocol

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.wrappers import training as brax_training
from mujoco import mjx
from mujoco_playground import wrapper

from drdiag.envs import go1
from drdiag.envs.samplers import RegionSampler


class PropertySpec(Protocol):
    name: str
    key: str
    unit: str

    def apply(self, model: mjx.Model, value: jax.Array) -> mjx.Model: ...


class Payload:
    """Extra mass carried by the trunk, in kg (docs/03 §1).

    Modelled as mass added at the trunk's centre of mass, spread like the trunk itself: the trunk's
    body_mass becomes m0 + dm, its inertia is scaled by (m0 + dm) / m0, and its CoM does not move.
    body_subtreemass of the trunk and its ancestors is kept consistent (MJX uses it for subtree
    velocities). body_invweight0, which MJX uses only to set constraint softness, is left at its
    nominal value, as Playground's own mass randomization does (docs/06 Q21).
    """

    name = "payload"
    key = "payload_kg"
    unit = "kg"

    def __init__(self, mj_model: mujoco.MjModel, body: str = "trunk"):
        self.body_id = mj_model.body(body).id
        self.nominal_mass = float(mj_model.body_mass[self.body_id])
        # The body and all its ancestors (up to world) carry the payload in their subtree mass.
        chain, b = [], self.body_id
        while True:
            chain.append(b)
            if b == 0:
                break
            b = int(mj_model.body_parentid[b])
        mask = np.zeros(mj_model.nbody, dtype=np.float32)
        mask[chain] = 1.0
        self._subtree_mask = jp.asarray(mask)

    def apply(self, model: mjx.Model, value: jax.Array) -> mjx.Model:
        value = jp.asarray(value, jp.float32)
        mass = self.nominal_mass + value
        return model.replace(
            body_mass=model.body_mass.at[self.body_id].set(mass),
            body_inertia=model.body_inertia.at[self.body_id].multiply(mass / self.nominal_mass),
            body_subtreemass=model.body_subtreemass + value * self._subtree_mask,
        )


class MotorStrength:
    """Motor strength k: every motor delivers k times the torque it nominally would (docs/06 Q6).

    The Go1 actuators are MuJoCo position servos, torque = Kp * (ctrl - q), clipped to the torque
    limit (Kp in gainprm[0], -Kp in biasprm[1], biasprm[2] = -Kv = 0). Strength k scales the servo
    gain and the torque limit of all 12 motors by the same k: below the limit the delivered torque
    is k times the nominal, at the limit it is k times the nominal limit. The env's Kd is passive
    joint damping (dof_damping), not part of the motor, and stays nominal. k = 1 is the nominal model.
    """

    name = "motor"
    key = "motor_k"
    unit = "x nominal"

    def __init__(self, mj_model: mujoco.MjModel):
        del mj_model  # every actuator is a motor; nothing to look up

    def apply(self, model: mjx.Model, value: jax.Array) -> mjx.Model:
        k = jp.asarray(value, jp.float32)
        return model.replace(
            actuator_gainprm=model.actuator_gainprm.at[:, 0].multiply(k),
            actuator_biasprm=model.actuator_biasprm.at[:, 1:3].multiply(k),
            actuator_forcerange=model.actuator_forcerange * k,
        )


# Config "domain_randomization.type" -> property spec class. Friction keeps its own wrapper
# (drdiag.envs.friction, type "friction_regions").
REGION_TYPES: dict[str, Callable[[mujoco.MjModel], PropertySpec]] = {
    "payload_regions": Payload,
    "motor_regions": MotorStrength,
}


def spec_for(dr_cfg: dict, mj_model: mujoco.MjModel) -> PropertySpec:
    """Property spec for a run config's "domain_randomization" section."""
    try:
        return REGION_TYPES[dr_cfg["type"]](mj_model)
    except KeyError:
        raise ValueError(f"no property spec for domain_randomization type {dr_cfg.get('type')!r}") from None


class PropertyVmapWrapper(wrapper.Wrapper):
    """Vectorizes a single env; each env steps with the property value stored in its state."""

    def __init__(self, env, sampler: RegionSampler, spec: PropertySpec):
        super().__init__(env)
        self._sampler = sampler
        self.spec = spec
        self._rng_key = f"{spec.name}_rng"
        self._base_model = env.unwrapped.mjx_model
        self._privileged = _privileged(env, spec)

    @contextlib.contextmanager
    def _env_with(self, value: jax.Array):
        # Model-swap pattern of Playground's BraxDomainRandomizationVmapWrapper, except that the
        # wrapped chain (self.env) is what gets stepped, so single-env wrappers below this one
        # (actor obs, history) still apply.
        base = self.env.unwrapped
        old = base._mjx_model  # pylint: disable=protected-access
        try:
            base._mjx_model = self.spec.apply(self._base_model, value)  # pylint: disable=protected-access
            yield self.env
        finally:
            base._mjx_model = old  # pylint: disable=protected-access

    def _reset_one(self, rng: jax.Array, value: jax.Array, value_rng: jax.Array):
        with self._env_with(value) as env:
            state = env.reset(rng)
        info = dict(state.info)
        info[self.spec.key], info[self._rng_key] = value, value_rng
        # The property value goes wherever this run's privileged obs keeps it (go1.privileged_mode):
        # obs["mu"] for RMA runs (a no-op without that slot), the end of the actor obs for MLP teachers.
        state = go1.set_privileged_slot(state.replace(info=info), value)
        return go1.set_privileged(state, value) if self._privileged else state

    def reset(self, rng: jax.Array):
        """Batched reset; values drawn from the training sampler."""

        def one(key):
            k_env, k_val, k_next = jax.random.split(key, 3)
            return self._reset_one(k_env, self._sampler.sample(k_val), k_next)

        return jax.vmap(one)(rng)

    def reset_at(self, rng: jax.Array, values: jax.Array):
        """Batched reset at given property values (evaluation grids, replay)."""

        def one(key, v):
            k_env, k_next = jax.random.split(key)
            return self._reset_one(k_env, jp.asarray(v, jp.float32), k_next)

        return jax.vmap(one)(rng, values)

    def step(self, state, action: jax.Array):
        def one(s, a):
            with self._env_with(s.info[self.spec.key]) as env:
                return env.step(s, a)

        return jax.vmap(one)(state, action)


class ResampleOnDone(wrapper.Wrapper):
    """Draws a fresh value wherever an episode ended this step (must sit above the auto-reset)."""

    def __init__(self, env, sampler: RegionSampler, spec: PropertySpec):
        super().__init__(env)
        self._sampler = sampler
        self._key = spec.key
        self._rng_key = f"{spec.name}_rng"
        self._privileged = _privileged(env, spec)

    def step(self, state, action: jax.Array):
        state = self.env.step(state, action)
        keys = jax.vmap(jax.random.split)(state.info[self._rng_key])
        new = jax.vmap(self._sampler.sample)(keys[:, 1])
        done = state.done.astype(bool)
        info = dict(state.info)
        info[self._key] = jp.where(done, new, state.info[self._key])
        info[self._rng_key] = keys[:, 0]
        # The auto-reset restored the episode's cached first obs, whose privileged slot holds an old
        # value: the next episode's first action must already see the new one.
        state = go1.set_privileged_slot(state.replace(info=info), info[self._key])
        return go1.set_privileged(state, new, where=done) if self._privileged else state


def _privileged(env, spec: PropertySpec) -> bool:
    """Does the actor obs below carry this property's value appended (an MLP teacher run)? Walks the
    wrapper chain. RMA runs keep the value in a separate obs slot instead (go1.set_privileged_slot)."""
    e = env
    while e is not None:
        key = getattr(e, "privileged_key", None)
        if key is not None:
            if key != spec.key:
                raise ValueError(f"actor obs carries {key!r} but this wrapper randomizes {spec.key!r}")
            return True
        e = getattr(e, "env", None)
    return False


def wrap_for_training(
    env,
    sampler: RegionSampler,
    spec: PropertySpec,
    episode_length: int = 1000,
    action_repeat: int = 1,
    randomization_fn=None,
):
    """Drop-in for `wrapper.wrap_for_brax_training` (pass as ppo.train's `wrap_env_fn`)."""
    if randomization_fn is not None:
        raise ValueError("property DR replaces the stock randomization_fn; don't pass both")
    env = PropertyVmapWrapper(env, sampler, spec)
    env = brax_training.EpisodeWrapper(env, episode_length, action_repeat)
    env = wrapper.BraxAutoResetWrapper(env)
    return ResampleOnDone(env, sampler, spec)


def wrap_for_training_from_config(env, dr_cfg: dict, **kwargs):
    """`wrap_for_training` with the sampler and spec built from a run config's DR section."""
    return wrap_for_training(env, RegionSampler.from_config(dr_cfg), spec_for(dr_cfg, env.mj_model), **kwargs)
