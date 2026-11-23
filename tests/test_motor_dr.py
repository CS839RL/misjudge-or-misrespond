"""Per-episode motor-strength DR (drdiag.envs.property_dr.MotorStrength) on the Go1 env."""

import jax
import jax.numpy as jp
import numpy as np
import pytest
from mujoco import mjx
from mujoco_playground import registry

from drdiag.analysis import evaluate
from drdiag.envs import go1, property_dr, state_io
from drdiag.envs.samplers import RegionSampler

ENV_NAME = "Go1JoystickFlatTerrain"
SAMPLER = RegionSampler(low=0.5, high=1.2, hole=(0.7, 0.8), rare=(0.5, 0.55), rho_rare=0.05)
N_ENVS = 8
DR_CFG = {"type": "motor_regions", "train_range": [0.5, 1.2], "hole": [0.7, 0.8], "rare_band": [0.5, 0.55]}


@pytest.fixture(scope="module")
def env():
    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = "jax"
    return registry.load(ENV_NAME, config=cfg)


@pytest.fixture(scope="module")
def spec(env):
    return property_dr.MotorStrength(env.mj_model)


def _bitwise_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(la, lb))


def test_apply_scales_servo_gain_and_torque_limit_only(env, spec):
    base = env.unwrapped.mjx_model
    model = spec.apply(base, 0.6)
    np.testing.assert_allclose(np.asarray(model.actuator_gainprm[:, 0]), 0.6 * np.asarray(base.actuator_gainprm[:, 0]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(model.actuator_biasprm[:, 1]), 0.6 * np.asarray(base.actuator_biasprm[:, 1]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(model.actuator_forcerange), 0.6 * np.asarray(base.actuator_forcerange), rtol=1e-6)
    # Passive joint damping (the env's Kd), masses and the floor are not the motor: unchanged.
    for field in ("dof_damping", "dof_frictionloss", "dof_armature", "body_mass", "geom_friction", "actuator_ctrlrange"):
        assert _bitwise_equal(getattr(model, field), getattr(base, field)), field
    # Strength 1 is the nominal model.
    nominal = spec.apply(base, 1.0)
    for field in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"):
        assert _bitwise_equal(getattr(nominal, field), getattr(base, field)), field


def test_spec_for_config_type(env):
    assert isinstance(property_dr.spec_for(DR_CFG, env.mj_model), property_dr.MotorStrength)


@pytest.mark.slow
def test_delivered_torque_is_k_times_nominal(env, spec):
    # The torque MJX actually applies, from the same pose and targets: k x nominal below the
    # torque limit, and k x the nominal limit when the servo saturates.
    base = env.unwrapped.mjx_model
    data = jax.jit(env.reset)(jax.random.PRNGKey(0)).data
    lo, hi = np.asarray(env.mj_model.actuator_ctrlrange).T
    qpos0 = np.asarray(data.qpos)
    forward = jax.jit(mjx.forward)

    def torque(model, joint_q, ctrl):
        qpos = jp.asarray(qpos0).at[7:].set(joint_q)
        d = data.replace(qpos=qpos, qvel=jp.zeros_like(data.qvel), ctrl=jp.asarray(ctrl, jp.float32))
        return np.asarray(forward(model, d).actuator_force)

    small = (qpos0[7:], qpos0[7:] + 0.1)  # 35 x 0.1 = 3.5 N m, well under every limit
    large = (lo, hi)  # error = full control range: saturates every motor
    nominal_small, nominal_large = torque(base, *small), torque(base, *large)
    limit = np.asarray(env.mj_model.actuator_forcerange)[:, 1]
    assert np.all(np.abs(nominal_small) < 0.5 * limit)
    np.testing.assert_allclose(nominal_large, limit, rtol=1e-6)
    for k in (0.3, 0.6, 1.2):
        model = spec.apply(base, k)
        np.testing.assert_allclose(torque(model, *small), k * nominal_small, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(torque(model, *large), k * limit, rtol=1e-5)


@pytest.mark.slow
def test_simulator_carries_the_stored_strength(env, spec):
    # Each env steps with its own k: same reset and actions, only k differs -> weaker motors sag
    # more under the same targets; the stored k survives the step; the shared model is untouched.
    venv = property_dr.PropertyVmapWrapper(env, SAMPLER, spec)
    k = jp.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
    keys = jp.tile(jax.random.PRNGKey(0)[None], (N_ENVS, 1))  # identical resets
    state = jax.jit(venv.reset_at)(keys, k)
    step = jax.jit(venv.step)
    for _ in range(50):  # 1 s holding the default pose under gravity
        state = step(state, jp.zeros((N_ENVS, env.action_size)))
    np.testing.assert_array_equal(np.asarray(state.info[spec.key]), np.asarray(k))
    height = np.asarray(state.data.qpos[:, 2])
    assert np.all(np.diff(height) > 0), f"trunk height should rise with motor strength, got {height}"
    gain0 = float(env.mj_model.actuator_gainprm[0, 0])
    assert float(env.unwrapped.mjx_model.actuator_gainprm[0, 0]) == pytest.approx(gain0)


@pytest.mark.slow
def test_strength_resampled_exactly_at_episode_ends(env, spec):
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
    assert np.all((vals >= 0.5) & (vals <= 1.2)) and not np.any((vals > 0.7) & (vals < 0.8))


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
    # Save at step k, reload, continue: bitwise equal to the uninterrupted run, strength included.
    run_cfg = {
        "obs": {"strip_linvel": True, "history_len": 3},
        "fall": {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60},
    }
    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = "jax"
    base = go1.make_env(ENV_NAME, cfg, run_cfg)
    venv = property_dr.PropertyVmapWrapper(base, SAMPLER, property_dr.MotorStrength(base.mj_model))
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
    np.testing.assert_array_equal(np.asarray(restored.info["motor_k"]), np.asarray(state_k.info["motor_k"]))
    assert _bitwise_equal(run(restored, actions[k:]), uninterrupted)


def test_evaluation_env_for_motor_runs(env):
    penv = evaluate.property_env({"domain_randomization": DR_CFG}, env)
    assert (penv.name, penv.key) == ("motor", "motor_k")
    assert isinstance(penv.venv, property_dr.PropertyVmapWrapper)
    assert [penv.region(v) for v in (0.52, 0.6, 0.75, 1.0, 0.4, 1.3)] == ["rare", "common", "hole", "common", "beyond", "beyond"]
