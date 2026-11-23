"""Per-episode payload DR (drdiag.envs.property_dr) on the Go1 env."""

import jax
import jax.numpy as jp
import numpy as np
import pytest
from mujoco_playground import registry

from drdiag.envs import go1, property_dr, state_io
from drdiag.envs.samplers import RegionSampler

ENV_NAME = "Go1JoystickFlatTerrain"
SAMPLER = RegionSampler(low=0.0, high=5.0, hole=(2.0, 3.0), rare=(3.5, 4.5), rho_rare=0.05)
N_ENVS = 8
G = 9.81


@pytest.fixture(scope="module")
def env():
    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = "jax"
    return registry.load(ENV_NAME, config=cfg)


@pytest.fixture(scope="module")
def spec(env):
    return property_dr.Payload(env.mj_model)


def _bitwise_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(la, lb))


def test_apply_sets_trunk_mass_inertia_and_subtree_mass(env, spec):
    base = env.unwrapped.mjx_model
    m0 = float(env.mj_model.body_mass[spec.body_id])
    model = spec.apply(base, 3.0)
    np.testing.assert_allclose(float(model.body_mass[spec.body_id]), m0 + 3.0, rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(model.body_inertia[spec.body_id]),
        np.asarray(base.body_inertia[spec.body_id]) * (m0 + 3.0) / m0,
        rtol=1e-6,
    )
    # Only the trunk's own mass changes; subtree mass rises for the trunk and world, nowhere else.
    others = np.arange(env.mj_model.nbody) != spec.body_id
    np.testing.assert_array_equal(np.asarray(model.body_mass)[others], np.asarray(base.body_mass)[others])
    d_subtree = np.asarray(model.body_subtreemass) - np.asarray(base.body_subtreemass)
    expected = np.zeros(env.mj_model.nbody)
    expected[[0, spec.body_id]] = 3.0
    np.testing.assert_allclose(d_subtree, expected, atol=1e-5)
    # Zero payload is the nominal model.
    assert _bitwise_equal(spec.apply(base, 0.0).body_mass, base.body_mass)


def test_spec_for_config_types(env):
    assert isinstance(property_dr.spec_for({"type": "payload_regions"}, env.mj_model), property_dr.Payload)
    with pytest.raises(ValueError):
        property_dr.spec_for({"type": "friction_regions"}, env.mj_model)  # friction has its own wrapper


@pytest.mark.slow
def test_simulator_carries_the_stored_payload(env, spec):
    # Standing with zero action, the ground's total vertical force on the robot must equal its total
    # weight, (nominal mass + payload) * g. qfrc_constraint[2] is that force on the free joint's z dof.
    # Kept at <= 4 kg: with zero action (PD holding the default pose) the robot can buckle and
    # collapse from ~5 kg up, depending on the random initial velocities of the reset.
    venv = property_dr.PropertyVmapWrapper(env, SAMPLER, spec)
    payload = jp.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
    state = jax.jit(venv.reset_at)(jax.random.split(jax.random.PRNGKey(0), N_ENVS), payload)
    step, action = jax.jit(venv.step), jp.zeros((N_ENVS, env.action_size))
    fz = []
    for t in range(150):  # 3 s; settled after ~2 s
        state = step(state, action)
        if t >= 100:
            fz.append(np.asarray(state.data.qfrc_constraint[:, 2]))
    weight = (env.mj_model.body_mass.sum() + np.asarray(payload)) * G
    np.testing.assert_allclose(np.mean(fz, axis=0), weight, rtol=5e-3)
    np.testing.assert_array_equal(np.asarray(state.info[spec.key]), np.asarray(payload))
    assert not np.asarray(state.done).any()
    # The shared model is untouched.
    m0 = float(env.mj_model.body_mass[spec.body_id])
    assert float(env.unwrapped.mjx_model.body_mass[spec.body_id]) == pytest.approx(m0)


@pytest.mark.slow
def test_payload_resampled_exactly_at_episode_ends(env, spec):
    episode_length = 5
    tenv = property_dr.wrap_for_training(env, SAMPLER, spec, episode_length=episode_length)
    reset, step = jax.jit(tenv.reset), jax.jit(tenv.step)
    state = reset(jax.random.split(jax.random.PRNGKey(1), N_ENVS))
    action = jp.zeros((N_ENVS, env.action_size))
    vals, dones = [np.asarray(state.info[spec.key])], []
    for _ in range(3 * episode_length):
        state = step(state, action)
        vals.append(np.asarray(state.info[spec.key]))
        dones.append(np.asarray(state.done).astype(bool))
    vals, dones = np.stack(vals), np.stack(dones)
    # Standing still for 5 steps never falls, so episodes end on the time limit, all together.
    assert dones.sum(axis=0).tolist() == [3] * N_ENVS
    np.testing.assert_array_equal(vals[1:] != vals[:-1], dones)
    # Every value drawn is a valid training sample.
    assert np.all((vals >= 0.0) & (vals <= 5.0)) and not np.any((vals > 2.0) & (vals < 3.0))


@pytest.mark.slow
def test_training_wrapper_is_deterministic(env, spec):
    tenv = property_dr.wrap_for_training(env, SAMPLER, spec, episode_length=4)
    reset, step = jax.jit(tenv.reset), jax.jit(tenv.step)

    def run():
        s = reset(jax.random.split(jax.random.PRNGKey(2), N_ENVS))
        for _ in range(9):
            s = step(s, jp.full((N_ENVS, env.action_size), 0.1))
        return s

    assert _bitwise_equal(run(), run())


@pytest.mark.slow
def test_restore_and_continue_through_full_env_chain(tmp_path):
    # Save at step k, reload, continue: bitwise equal to the uninterrupted run, payload included.
    run_cfg = {
        "obs": {"strip_linvel": True, "history_len": 3},
        "fall": {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60},
    }
    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = "jax"
    base = go1.make_env(ENV_NAME, cfg, run_cfg)
    venv = property_dr.PropertyVmapWrapper(base, SAMPLER, property_dr.Payload(base.mj_model))
    n, k, t = 4, 7, 15
    actions = jax.random.uniform(jax.random.PRNGKey(9), (t, n, 12), minval=-0.5, maxval=0.5)
    step = jax.jit(venv.step)

    def run(s, acts):
        for a in acts:
            s = step(s, a)
        return s

    state0 = jax.jit(venv.reset)(jax.random.split(jax.random.PRNGKey(0), n))
    uninterrupted = run(state0, actions)
    state_k = run(state0, actions[:k])
    state_io.save_state(tmp_path / "state.pkl", state_k)
    restored, _, meta = state_io.load_state(tmp_path / "state.pkl")
    state_io.check_replayable(meta)
    np.testing.assert_array_equal(np.asarray(restored.info["payload_kg"]), np.asarray(state_k.info["payload_kg"]))
    assert _bitwise_equal(run(restored, actions[k:]), uninterrupted)


def test_rejects_stock_randomization_fn(env, spec):
    with pytest.raises(ValueError):
        property_dr.wrap_for_training(env, SAMPLER, spec, randomization_fn=lambda m: (m, m))
