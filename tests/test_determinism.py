"""M2 determinism checks through the full env chain with the MLP-H policy (docs/05 M2).

Untrained policy (random init, non-trivial normaliser) at low-to-moderate μ so that most envs fall
within a few seconds. On a GPU the same checks run on a trained policy via `scripts/m2_determinism.py`.
"""

import jax
import jax.numpy as jp
import pytest
from brax.training.acme import running_statistics, specs
from mujoco_playground import registry

from drdiag.analysis import determinism
from drdiag.envs import friction, go1
from drdiag.envs.samplers import RegionSampler
from drdiag.policies import mlp_history

ENV_NAME = "Go1JoystickFlatTerrain"
RUN_CFG = {
    "obs": {"strip_linvel": True, "history_len": 3},
    "fall": {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60},
}
N, T, K = 8, 120, 15


@pytest.fixture(scope="module")
def setup():
    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = "jax"
    env = friction.FrictionVmapWrapper(go1.make_env(ENV_NAME, cfg, RUN_CFG), RegionSampler(low=0.0, high=2.0))
    networks = mlp_history.make_ppo_networks(
        env.observation_size,
        env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(32, 32),
        value_hidden_layer_sizes=(16,),
        value_obs_key="privileged_state",
    )
    key = jax.random.PRNGKey(0)
    state0 = jax.jit(env.reset_at)(jax.random.split(key, N), jp.linspace(0.05, 1.0, N))
    spec = jax.tree_util.tree_map(
        lambda s: specs.Array(s, jp.float32), env.observation_size, is_leaf=lambda x: isinstance(x, tuple)
    )
    normalizer = running_statistics.update(running_statistics.init_state(spec), state0.obs)
    params = (normalizer, networks.policy_network.init(key), networks.value_network.init(key))
    return env, networks, params, state0


@pytest.mark.slow
@pytest.mark.parametrize("deterministic", [True, False], ids=["mean_action", "sampled_action"])
def test_determinism_checks(setup, deterministic, tmp_path):
    env, networks, params, state0 = setup
    report = determinism.run_checks(
        env, networks, params, state0, num_steps=T, save_step=K, deterministic=deterministic, work_dir=tmp_path
    )
    for name in determinism.CHECKS:
        assert report[name]["ok"], (name, report[name])
    assert report["fall_replay"]["falls_after_save_step"] >= N // 2  # the fall check had falls to check
    assert report["all_ok"]
