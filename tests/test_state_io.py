"""Save / restore round trip through the full env chain (friction DR, actor obs + history, fall rule)."""

import pickle

import jax
import jax.numpy as jp
import numpy as np
import pytest
from mujoco_playground import registry

from drdiag.envs import friction, go1, state_io
from drdiag.envs.samplers import RegionSampler

ENV_NAME = "Go1JoystickFlatTerrain"
RUN_CFG = {
    "obs": {"strip_linvel": True, "history_len": 3},
    "fall": {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60},
}
N, K, T = 4, 7, 15


@pytest.fixture(scope="module")
def venv():
    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = "jax"
    return friction.FrictionVmapWrapper(go1.make_env(ENV_NAME, cfg, RUN_CFG), RegionSampler(low=0.2, high=1.2))


def _actions(t0, t1):
    a = jax.random.uniform(jax.random.PRNGKey(9), (T, N, 12), minval=-0.5, maxval=0.5)
    return a[t0:t1]


def _run(venv, state, actions):
    step = jax.jit(venv.step)
    for a in actions:
        state = step(state, a)
    return state


def _bitwise_equal(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(la, lb))


@pytest.mark.slow
def test_restore_and_continue_is_bitwise_identical(venv, tmp_path):
    state0 = jax.jit(venv.reset)(jax.random.split(jax.random.PRNGKey(0), N))
    uninterrupted = _run(venv, state0, _actions(0, T))

    state_k = _run(venv, state0, _actions(0, K))
    path = tmp_path / "state.pkl"
    state_io.save_state(path, state_k, extras={"act_key": jax.random.PRNGKey(5)}, meta={"note": "test"})
    restored, extras, meta = state_io.load_state(path)
    state_io.check_replayable(meta)

    assert _bitwise_equal(restored, state_k)
    np.testing.assert_array_equal(np.asarray(restored.info[friction.MU_KEY]), np.asarray(state_k.info[friction.MU_KEY]))
    np.testing.assert_array_equal(np.asarray(extras["act_key"]), np.asarray(jax.random.PRNGKey(5)))
    assert meta["note"] == "test" and "versions" in meta and "git_commit" in meta
    assert _bitwise_equal(_run(venv, restored, _actions(K, T)), uninterrupted)


def test_refuses_other_versions(tmp_path):
    path = tmp_path / "state.pkl"
    state_io.save_state(path, {"x": jp.zeros(3)})
    record = pickle.loads(path.read_bytes())
    record["meta"]["versions"] = {**record["meta"]["versions"], "mujoco": "0.0.0"}
    path.write_bytes(pickle.dumps(record))
    with pytest.raises(ValueError, match="same package versions"):
        state_io.load_state(path)


def test_refuses_replay_on_another_device_kind():
    with pytest.raises(RuntimeError, match="same device kind"):
        state_io.check_replayable({"device_kind": "Some Other GPU"})
