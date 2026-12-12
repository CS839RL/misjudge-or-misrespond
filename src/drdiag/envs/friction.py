"""Floor-friction domain randomization, resampled every episode (docs/06 Q18).

Replaces the stock Go1 DR entirely: only the floor's sliding friction changes; masses, CoM, joint
offsets/friction and armature stay nominal (docs/06 Q7). Sensor noise is env config, not DR, so it
stays as configured.

mu lives in `state.info["friction_mu"]`, not in a batched model held by a wrapper, so a saved State
carries its own friction and a replay restores it with the rest of the state.

    FrictionVmapWrapper   replaces Brax's VmapWrapper: per env, builds the model with the floor's
                          friction set to that env's mu, then resets / steps the env with it
    ResampleOnDone        on top of the auto-reset wrapper: where an episode ended (fall or time
                          limit), draws a new mu for the next episode

Playground's auto-reset (full_reset=False) restarts an env from its cached first state and does
not reset `info`, so resampling has to happen above it, where the final `done` is visible.
"""

import contextlib

import jax
import jax.numpy as jp
from brax.envs.wrappers import training as brax_training
from mujoco_playground import wrapper

from drdiag.envs import go1
from drdiag.envs.samplers import RegionSampler

MU_KEY = "friction_mu"
RNG_KEY = "friction_rng"


class FrictionVmapWrapper(wrapper.Wrapper):
    """Vectorizes a single env; each env steps with the floor friction stored in its state."""

    def __init__(self, env, sampler: RegionSampler, floor_geom: str = "floor"):
        super().__init__(env)
        self._sampler = sampler
        self._floor = env.mj_model.geom(floor_geom).id
        # The floor's priority makes its friction win in every contact (CLAUDE.md §8); without it
        # MuJoCo would take the max of floor and foot friction and mu would not be what we set.
        others = [p for g, p in enumerate(env.mj_model.geom_priority) if g != self._floor]
        if env.mj_model.geom_priority[self._floor] <= max(others):
            raise ValueError("floor geom must have the highest priority for its friction to be effective")
        self._base_model = env.unwrapped.mjx_model

    @contextlib.contextmanager
    def _env_with_mu(self, mu: jax.Array):
        # Model-swap pattern of Playground's BraxDomainRandomizationVmapWrapper, except that the
        # wrapped chain (self.env) is what gets stepped, so single-env wrappers below this one
        # (actor obs, history) still apply.
        base = self.env.unwrapped
        old = base._mjx_model  # pylint: disable=protected-access
        friction = self._base_model.geom_friction.at[self._floor, 0].set(mu)
        try:
            base._mjx_model = self._base_model.replace(geom_friction=friction)  # pylint: disable=protected-access
            yield self.env
        finally:
            base._mjx_model = old  # pylint: disable=protected-access

    def _reset_one(self, rng: jax.Array, mu: jax.Array, mu_rng: jax.Array):
        with self._env_with_mu(mu) as env:
            state = env.reset(rng)
        info = dict(state.info)
        info[MU_KEY], info[RNG_KEY] = mu, mu_rng
        return go1.set_privileged_slot(state.replace(info=info), mu)

    def reset(self, rng: jax.Array):
        """Batched reset; mu drawn from the training sampler."""

        def one(key):
            k_env, k_mu, k_next = jax.random.split(key, 3)
            return self._reset_one(k_env, self._sampler.sample(k_mu), k_next)

        return jax.vmap(one)(rng)

    def reset_at(self, rng: jax.Array, mu: jax.Array):
        """Batched reset at given friction values (evaluation grids, replay)."""

        def one(key, m):
            k_env, k_next = jax.random.split(key)
            return self._reset_one(k_env, jp.asarray(m, jp.float32), k_next)

        return jax.vmap(one)(rng, mu)

    def step(self, state, action: jax.Array):
        def one(s, a):
            with self._env_with_mu(s.info[MU_KEY]) as env:
                return env.step(s, a)

        return jax.vmap(one)(state, action)


class ResampleOnDone(wrapper.Wrapper):
    """Draws a fresh mu wherever an episode ended this step (must sit above the auto-reset)."""

    def __init__(self, env, sampler: RegionSampler):
        super().__init__(env)
        self._sampler = sampler

    def step(self, state, action: jax.Array):
        state = self.env.step(state, action)
        keys = jax.vmap(jax.random.split)(state.info[RNG_KEY])
        new_mu = jax.vmap(self._sampler.sample)(keys[:, 1])
        info = dict(state.info)
        info[MU_KEY] = jp.where(state.done.astype(bool), new_mu, state.info[MU_KEY])
        info[RNG_KEY] = keys[:, 0]
        # The auto-reset restored the cached first obs (old mu in a privileged obs slot): refresh it.
        return go1.set_privileged_slot(state.replace(info=info), info[MU_KEY])


def wrap_for_training(
    env,
    sampler: RegionSampler,
    episode_length: int = 1000,
    action_repeat: int = 1,
    randomization_fn=None,
):
    """Drop-in for `wrapper.wrap_for_brax_training` (pass as ppo.train's `wrap_env_fn`)."""
    if randomization_fn is not None:
        raise ValueError("friction DR replaces the stock randomization_fn; don't pass both")
    env = FrictionVmapWrapper(env, sampler)
    env = brax_training.EpisodeWrapper(env, episode_length, action_repeat)
    env = wrapper.BraxAutoResetWrapper(env)
    return ResampleOnDone(env, sampler)
