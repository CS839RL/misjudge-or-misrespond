"""Facts about the stock Playground Go1 env that the project's design relies on.

These pin *upstream* behaviour (playground 0.2.0, pinned in pyproject.toml), as
recorded by scripts/inspect_env.py in M0. If one fails after a dependency bump, the
corresponding doc section and our env wrappers must be revisited — don't just update the
expected value. Our own env modifications (M1) are tested elsewhere.
"""

import jax
import jax.numpy as jp
import numpy as np
import pytest
from mujoco import mjx
from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params

ENV_NAME = "Go1JoystickFlatTerrain"


@pytest.fixture(scope="module")
def env():
    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = "jax"
    cfg.noise_config.level = 0.0
    return registry.load(ENV_NAME, config=cfg)


def test_default_config(env):
    cfg = registry.get_default_config(ENV_NAME)
    assert cfg.ctrl_dt == 0.02 and cfg.sim_dt == 0.004
    assert cfg.episode_length == 1000
    # Default backend is Warp; we must always override to "jax" (docs/04, determinism).
    assert cfg.impl == "warp"
    assert cfg.pert_config.enable is False
    assert cfg.history_len == 1  # defined but unused by the env: history stacking is ours


def test_floor_friction_is_effective_via_priority(env):
    m = env.mj_model
    floor = m.geom("floor").id
    assert m.geom_priority[floor] == 1 and m.geom_condim[floor] == 3
    for name in ("FR", "FL", "RR", "RL"):
        assert m.geom_priority[m.geom(name).id] < m.geom_priority[floor]


def test_only_feet_collide_with_floor(env):
    # Stock scene is "feetonly": the trunk cannot touch the floor, so "base contact"
    # cannot be detected by contact without changing the scene (docs/03 §3).
    m = env.mj_model
    floor = m.geom("floor").id
    colliders = {
        m.geom(g).name
        for g in range(m.ngeom)
        if g != floor
        and ((m.geom_contype[g] & m.geom_conaffinity[floor]) or (m.geom_contype[floor] & m.geom_conaffinity[g]))
    }
    assert colliders == {"FR", "FL", "RR", "RL"}


def test_actuators_are_position_servos_with_joint_damping_kd(env):
    m = env.mj_model
    assert np.allclose(m.actuator_gainprm[:, 0], 35.0)
    assert np.allclose(m.actuator_biasprm[:, 1], -35.0)
    assert np.allclose(m.actuator_biasprm[:, 2], 0.0)  # no actuator-side Kd ...
    assert np.allclose(m.dof_damping[6:], 0.5)  # ... Kd is passive joint damping
    assert np.allclose(np.abs(m.actuator_forcerange).max(axis=1), [23.7, 23.7, 35.55] * 4)


@pytest.mark.slow
def test_actor_obs_layout(env):
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    s = np.asarray(state.obs["state"])
    assert s.shape == (48,) and state.obs["privileged_state"].shape == (123,)
    # Base linear velocity leaks into the actor obs (must be stripped, CLAUDE.md §8).
    assert np.allclose(s[0:3], env.get_local_linvel(state.data), atol=1e-6)
    assert np.allclose(s[3:6], env.get_gyro(state.data), atol=1e-6)
    assert np.allclose(s[45:48], state.info["command"], atol=1e-6)
    # last_act slice (33:45) lags one step: obs after step t holds a_{t-1}.
    step = jax.jit(env.step)
    s1 = step(state, jp.full(env.action_size, 0.1))
    s2 = step(s1, jp.full(env.action_size, 0.2))
    assert np.allclose(s1.obs["state"][33:45], 0.0)
    assert np.allclose(s2.obs["state"][33:45], 0.1)


@pytest.mark.slow
def test_termination_is_upside_down_only(env):
    state = jax.jit(env.reset)(jax.random.PRNGKey(1))
    term = jax.jit(lambda d: env._get_termination(mjx.forward(env.mjx_model, d)))  # pylint: disable=protected-access
    q, zero_v = state.data.qpos, jp.zeros_like(state.data.qvel)

    def done(qpos):
        return bool(term(state.data.replace(qpos=qpos, qvel=zero_v)))

    c, s = np.cos(np.deg2rad(40)), np.sin(np.deg2rad(40))
    assert not done(q)
    assert done(q.at[3:7].set(jp.array([0.0, 1.0, 0.0, 0.0])))  # upside down
    assert not done(q.at[3:7].set(jp.array([c, s, 0.0, 0.0])))  # 80 deg roll
    assert not done(q.at[2].set(0.02))  # trunk 2 cm off the floor, upright


@pytest.mark.slow
def test_stock_domain_randomization(env):
    model_v, _ = registry.get_domain_randomizer(ENV_NAME)(env.mjx_model, jax.random.split(jax.random.PRNGKey(2), 256))
    randomized = set()
    for name in vars(model_v):
        v, b = getattr(model_v, name), getattr(env.mjx_model, name, None)
        if hasattr(v, "shape") and hasattr(b, "shape") and v.shape == (256, *b.shape):
            if not np.allclose(np.asarray(v), np.asarray(b)[None]):
                randomized.add(name)
    # Mass/inertia/joint DR is on by default -> violates "other properties nominal" unless replaced.
    assert randomized == {"geom_friction", "body_mass", "body_ipos", "qpos0", "dof_frictionloss", "dof_armature"}
    mu = np.asarray(model_v.geom_friction[:, env.mj_model.geom("floor").id, 0])
    assert 0.4 <= mu.min() and mu.max() <= 1.0


def test_dr_is_sampled_once_per_env_not_per_episode():
    import inspect  # pylint: disable=import-outside-toplevel

    init_src = inspect.getsource(wrapper.BraxDomainRandomizationVmapWrapper.__init__)
    reset_src = inspect.getsource(wrapper.BraxDomainRandomizationVmapWrapper.reset)
    assert "randomization_fn(self.mjx_model)" in init_src
    assert "randomization_fn" not in reset_src


def test_brax_ppo_defaults():
    cfg = locomotion_params.brax_ppo_config(ENV_NAME)
    assert cfg.discounting == 0.97  # proposal says 0.99 (docs/06 Q5)
    assert cfg.num_envs == 8192 and cfg.num_timesteps == 200_000_000
    assert cfg.normalize_observations is True
    assert tuple(cfg.network_factory.policy_hidden_layer_sizes) == (512, 256, 128)
    assert cfg.network_factory.policy_obs_key == "state"
    assert cfg.network_factory.value_obs_key == "privileged_state"
