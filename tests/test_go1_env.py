"""Our Go1 env (drdiag.envs.go1): stock equivalence, actor obs, history stacking, fall rule."""

import jax
import jax.numpy as jp
import numpy as np
import pytest
from mujoco import mjx
from mujoco_playground import registry

from drdiag.envs import friction, go1
from drdiag.envs.samplers import RegionSampler

ENV_NAME = "Go1JoystickFlatTerrain"
FALL = {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60}
N = 4


def _cfg():
    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = "jax"
    return cfg


def _rollout(env, steps=6, seed=0):
    keys = jax.random.split(jax.random.PRNGKey(seed), N)
    actions = jax.random.uniform(jax.random.PRNGKey(seed + 1), (steps, N, env.action_size), minval=-0.3, maxval=0.3)
    state = jax.jit(jax.vmap(env.reset))(keys)
    step = jax.jit(jax.vmap(env.step))
    states = [state]
    for a in actions:
        state = step(state, a)
        states.append(state)
    return states


def _leaves_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(la, lb))


@pytest.mark.slow
def test_without_obs_and_fall_sections_it_is_the_stock_env():
    ours = _rollout(go1.make_env(ENV_NAME, _cfg(), {}))[-1]
    stock = _rollout(registry.load(ENV_NAME, config=_cfg()))[-1]
    assert _leaves_equal(ours, stock)


@pytest.mark.slow
def test_strip_linvel_drops_exactly_the_first_three_dims():
    stock = _rollout(registry.load(ENV_NAME, config=_cfg()))
    ours = _rollout(go1.make_env(ENV_NAME, _cfg(), {"obs": {"strip_linvel": True, "history_len": 1}}))
    for s, o in zip(stock, ours):
        assert o.obs["state"].shape == (N, 45)
        np.testing.assert_array_equal(np.asarray(o.obs["state"]), np.asarray(s.obs["state"])[:, 3:])
        np.testing.assert_array_equal(np.asarray(o.obs["privileged_state"]), np.asarray(s.obs["privileged_state"]))


@pytest.mark.slow
def test_history_stacks_oldest_first():
    h = 3
    env = go1.make_env(ENV_NAME, _cfg(), {"obs": {"strip_linvel": True, "history_len": h}})
    assert env.observation_size["state"] == (45 * h,)
    assert env.observation_size["privileged_state"] == (123,)
    frames = [np.asarray(s.obs["state"])[:, 3:] for s in _rollout(registry.load(ENV_NAME, config=_cfg()))]
    for t, s in enumerate(_rollout(env)):
        expected = np.concatenate([frames[max(t - k, 0)] for k in range(h - 1, -1, -1)], axis=1)
        np.testing.assert_array_equal(np.asarray(s.obs["state"]), expected)


@pytest.mark.slow
def test_history_restarts_after_auto_reset():
    # The auto-reset keeps info but restores the cached first obs, so history must not leak
    # across episodes.
    h, episode_length = 3, 4
    env = go1.make_env(ENV_NAME, _cfg(), {"obs": {"strip_linvel": True, "history_len": h}})
    sampler = RegionSampler(low=0.4, high=1.0)
    tenv = friction.wrap_for_training(env, sampler, episode_length=episode_length)
    state = jax.jit(tenv.reset)(jax.random.split(jax.random.PRNGKey(3), N))
    first = np.asarray(state.obs["state"])
    step = jax.jit(tenv.step)
    zeros = jp.zeros((N, env.action_size))
    for _ in range(episode_length):
        state = step(state, zeros)
    assert np.asarray(state.done).all()
    np.testing.assert_array_equal(np.asarray(state.obs["state"]), first)
    state = step(state, zeros)
    np.testing.assert_array_equal(np.asarray(state.obs["state"])[:, : 45 * (h - 1)], first[:, : 45 * (h - 1)])


def _posed_termination(env, qpos_fn):
    state = jax.jit(env.reset)(jax.random.PRNGKey(4))
    data = state.data.replace(qpos=qpos_fn(state.data.qpos), qvel=jp.zeros_like(state.data.qvel))
    return bool(jax.jit(lambda d: env._get_termination(mjx.forward(env.mjx_model, d)))(data))  # pylint: disable=protected-access


def _roll(deg):
    half = np.deg2rad(deg) / 2
    return lambda q: q.at[3:7].set(jp.array([np.cos(half), np.sin(half), 0.0, 0.0]))


@pytest.mark.slow
@pytest.mark.parametrize(
    "pose, falls",
    [
        ("upright", False),
        ("height_0.16", False),
        ("height_0.14", True),
        ("roll_55", False),
        ("roll_65", True),
        ("upside_down", True),
    ],
)
def test_height_tilt_fall_rule(pose, falls):
    env = go1.make_env(ENV_NAME, _cfg(), {"fall": FALL})
    poses = {
        "upright": lambda q: q,
        "height_0.16": lambda q: q.at[2].set(0.16),
        "height_0.14": lambda q: q.at[2].set(0.14),
        "roll_55": _roll(55),
        "roll_65": _roll(65),
        "upside_down": _roll(180),
    }
    assert _posed_termination(env, poses[pose]) is falls


@pytest.mark.slow
def test_stock_rule_is_unchanged():
    env = go1.make_env(ENV_NAME, _cfg(), {})
    assert _posed_termination(env, _roll(80)) is False
    assert _posed_termination(env, lambda q: q.at[2].set(0.02)) is False
    assert _posed_termination(env, _roll(180)) is True


@pytest.mark.slow
def test_fall_rule_drives_the_termination_penalty():
    env = go1.make_env(ENV_NAME, _cfg(), {"fall": FALL})
    state = jax.jit(env.reset)(jax.random.PRNGKey(5))
    data = state.data.replace(qpos=_roll(75)(state.data.qpos), qvel=jp.zeros_like(state.data.qvel))
    state = jax.jit(env.step)(state.replace(data=mjx.forward(env.mjx_model, data)), jp.zeros(env.action_size))
    assert bool(state.done)
    assert float(state.metrics["reward/termination"]) == pytest.approx(-1.0)
