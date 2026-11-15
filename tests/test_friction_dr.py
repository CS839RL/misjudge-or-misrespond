"""Per-episode floor-friction DR (drdiag.envs.friction) on the Go1 env."""

import jax
import jax.numpy as jp
import numpy as np
import pytest
from mujoco_playground import registry

from drdiag.envs import friction
from drdiag.envs.samplers import RegionSampler

ENV_NAME = "Go1JoystickFlatTerrain"
SAMPLER = RegionSampler(low=0.2, high=1.2, hole=(0.45, 0.55), rare=(0.9, 1.0), rho_rare=0.05)
N_ENVS = 8


@pytest.fixture(scope="module")
def env():
    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = "jax"
    return registry.load(ENV_NAME, config=cfg)


def _floor_contact_mu(state, floor_id):
    c = state.data._impl.contact  # pylint: disable=protected-access  # batched: (n_envs, n_contacts)
    is_floor = (np.asarray(c.geom1) == floor_id) | (np.asarray(c.geom2) == floor_id)
    assert is_floor.all(axis=1).any(), "expected floor contacts"
    return np.asarray(c.friction[..., 0]), is_floor


@pytest.mark.slow
def test_simulator_uses_the_stored_mu(env):
    # The friction MJX actually puts into each foot-floor contact must equal info["friction_mu"].
    venv = friction.FrictionVmapWrapper(env, SAMPLER)
    mu = jp.array([0.21, 0.35, 0.6, 0.8, 0.95, 1.19, 0.3, 1.0])
    state = jax.jit(venv.reset_at)(jax.random.split(jax.random.PRNGKey(0), N_ENVS), mu)
    state = jax.jit(venv.step)(state, jp.zeros((N_ENVS, env.action_size)))
    contact_mu, is_floor = _floor_contact_mu(state, env.mj_model.geom("floor").id)
    expected = np.broadcast_to(np.asarray(mu)[:, None], contact_mu.shape)
    np.testing.assert_allclose(contact_mu[is_floor], expected[is_floor], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(state.info[friction.MU_KEY]), np.asarray(mu))
    # The shared model is untouched (stock floor friction 0.6).
    assert float(env.unwrapped.mjx_model.geom_friction[env.mj_model.geom("floor").id, 0]) == pytest.approx(0.6)


@pytest.mark.slow
def test_mu_resampled_exactly_at_episode_ends(env):
    episode_length = 5
    tenv = friction.wrap_for_training(env, SAMPLER, episode_length=episode_length)
    reset, step = jax.jit(tenv.reset), jax.jit(tenv.step)
    state = reset(jax.random.split(jax.random.PRNGKey(1), N_ENVS))
    action = jp.zeros((N_ENVS, env.action_size))
    mus, dones = [np.asarray(state.info[friction.MU_KEY])], []
    for _ in range(3 * episode_length):
        state = step(state, action)
        mus.append(np.asarray(state.info[friction.MU_KEY]))
        dones.append(np.asarray(state.done).astype(bool))
    mus, dones = np.stack(mus), np.stack(dones)
    changed = mus[1:] != mus[:-1]
    # Standing still for 5 steps never falls, so episodes end on the time limit, all together.
    assert dones.sum(axis=0).tolist() == [3] * N_ENVS
    np.testing.assert_array_equal(changed, dones)
    # Every value drawn is a valid training sample.
    assert np.all((mus >= 0.2) & (mus <= 1.2)) and not np.any((mus > 0.45) & (mus < 0.55))


@pytest.mark.slow
def test_training_wrapper_is_deterministic(env):
    tenv = friction.wrap_for_training(env, SAMPLER, episode_length=4)
    reset, step = jax.jit(tenv.reset), jax.jit(tenv.step)

    def run():
        s = reset(jax.random.split(jax.random.PRNGKey(2), N_ENVS))
        for _ in range(9):
            s = step(s, jp.full((N_ENVS, env.action_size), 0.1))
        return s

    a, b = run(), run()
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b), strict=True):
        assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


def test_rejects_stock_randomization_fn(env):
    with pytest.raises(ValueError):
        friction.wrap_for_training(env, SAMPLER, randomization_fn=lambda m: (m, m))
