"""Privileged teacher: actor obs + true property value, and the recoverability check (CPU, untrained)."""

import copy

import jax
import jax.numpy as jp
import numpy as np
import pandas as pd
import pytest
from brax.training.acme import running_statistics, specs

from drdiag.analysis import diagnose, evaluate, record
from drdiag.envs import go1, property_dr
from drdiag.policies import mlp_history
from drdiag.train import stock

STUDENT = {
    "run_name": "test_student",
    "env_name": "Go1JoystickFlatTerrain",
    "env_overrides": {"impl": "jax"},
    "obs": {"strip_linvel": True, "history_len": 2},
    "fall": {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60},
    "domain_randomization": {"type": "payload_regions", "train_range": [0.0, 15.0], "hole": [9.0, 11.0]},
    "seed": 3,
}
TEACHER = {**copy.deepcopy(STUDENT), "run_name": "test_teacher",
           "obs": {"strip_linvel": True, "history_len": 1, "privileged": True},
           "domain_randomization": {"type": "payload_regions", "train_range": [0.0, 20.0]}}


def _env(cfg):
    env_cfg, _ = stock.resolve_configs(cfg)
    return go1.make_env(cfg["env_name"], env_cfg, cfg)


def _untrained(env, seed=0):
    networks = mlp_history.make_ppo_networks(
        env.observation_size, env.action_size, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(32, 32), value_hidden_layer_sizes=(16,), value_obs_key="privileged_state",
    )
    spec = jax.tree_util.tree_map(lambda s: specs.Array(s, jp.float32), env.observation_size,
                                  is_leaf=lambda x: isinstance(x, tuple))
    key = jax.random.PRNGKey(seed)
    return networks, (running_statistics.init_state(spec), networks.policy_network.init(key),
                      networks.value_network.init(key))


@pytest.fixture(scope="module")
def envs():
    return _env(STUDENT), _env(TEACHER)


def test_privileged_key_only_for_property_dr():
    assert go1.privileged_key(TEACHER) == "payload_kg"
    assert go1.privileged_key(STUDENT) is None
    friction = {**TEACHER, "domain_randomization": {"type": "friction_regions", "train_range": [0.2, 0.8]}}
    with pytest.raises(ValueError):
        go1.privileged_key(friction)


@pytest.mark.slow
def test_teacher_obs_is_newest_frame_plus_value(envs):
    student, teacher = envs
    assert teacher.observation_size["state"] == (46,)
    s_prop, t_prop = record.property_eval(STUDENT, student), record.property_eval(TEACHER, teacher)
    keys = jax.random.split(jax.random.PRNGKey(4), 3)
    values = jp.asarray([0.0, 7.5, 20.0])
    s, t = jax.jit(s_prop.venv.reset_at)(keys, values), jax.jit(t_prop.venv.reset_at)(keys, values)
    s_step, t_step = jax.jit(s_prop.venv.step), jax.jit(t_prop.venv.step)
    act = jp.zeros((3, student.action_size))
    for _ in range(4):
        np.testing.assert_array_equal(np.asarray(t.obs["state"][:, -1]), np.asarray(values))
        # Same simulator, same frames: the teacher's obs is the student's newest frame + the value.
        np.testing.assert_array_equal(np.asarray(t.obs["state"]),
                                      np.asarray(diagnose.teacher_obs(s.obs["state"], values, 45)))
        s, t = s_step(s, act), t_step(t, act)


@pytest.mark.slow
def test_new_episode_sees_its_new_value(envs):
    """After an auto-reset the cached first obs holds an old value; ResampleOnDone overwrites it."""
    _, teacher = envs
    venv = property_dr.wrap_for_training_from_config(teacher, TEACHER["domain_randomization"], episode_length=3)
    state = jax.jit(venv.reset)(jax.random.split(jax.random.PRNGKey(9), 4))
    step = jax.jit(venv.step)
    act = jp.zeros((4, teacher.action_size))
    seen_done = False
    for _ in range(8):
        state = step(state, act)
        seen_done |= bool(state.done.any())
        np.testing.assert_array_equal(np.asarray(state.obs["state"][:, -1]), np.asarray(state.info["payload_kg"]))
    assert seen_done


@pytest.fixture(scope="module")
def falls(envs, tmp_path_factory):
    student, _ = envs
    networks, params = _untrained(student)
    out = tmp_path_factory.mktemp("teacher")
    evaluate.evaluate(student, networks, params, {"run_cfg": STUDENT}, out, [0.0, 10.0, 25.0], 3, 2.0, [0.1, 0.3],
                      batch_size=4)
    return out, networks, params


@pytest.mark.slow
def test_teacher_check_and_labels(envs, falls):
    student, teacher = envs
    out, s_networks, s_params = falls
    t_networks, t_params = _untrained(teacher, seed=1)
    settings = diagnose.Settings(layers=("h0",), n_random=1, extra_s=0.3)
    res = diagnose.teacher_check(teacher, t_networks, t_params, {"run_cfg": TEACHER}, out, {"run_cfg": STUDENT},
                                 settings)
    n_falls = pd.read_parquet(out / "falls.parquet")["has_state"].sum()
    assert len(res) == n_falls > 0 and (res["condition"] == "teacher").all()
    assert (res["survived_s"] <= res["horizon_s"] + 1e-9).all()
    assert res.loc[res["value"] <= 20.0, "teacher_in_range"].all() and not res.loc[res["value"] > 20.0, "teacher_in_range"].any()

    # Labels: with the teacher, A_FAILS splits into UNRECOVERABLE / MISRESPONSE_CANDIDATE and nothing else moves.
    rng = np.random.default_rng(0)
    from drdiag.analysis.probes import Probe
    probes_by_layer = {"h0": Probe(w=rng.normal(size=32) / np.sqrt(32), b=5.0, alpha=1.0)}
    outcomes = diagnose.diagnose(student, s_networks, s_params, {"run_cfg": STUDENT}, out, probes_by_layer, settings)
    plain = diagnose.label(outcomes, "h0")
    split = diagnose.label(outcomes, "h0", teacher=res)
    assert "A_FAILS" not in set(split["label"])
    was = plain["label"] == "A_FAILS"
    assert (split.loc[~was, "label"] == plain.loc[~was, "label"]).all()
    t_fell = ~split["teacher_survived"].astype(bool)
    assert (split.loc[was & t_fell, "label"] == "UNRECOVERABLE").all()
    assert (split.loc[was & ~t_fell, "label"] == "MISRESPONSE_CANDIDATE").all()


def test_teacher_config_is_checked(envs, tmp_path):
    _, teacher = envs
    bad = {**TEACHER, "fall": {"rule": "stock"}}
    with pytest.raises(ValueError):
        diagnose.teacher_check(teacher, None, None, {"run_cfg": TEACHER}, tmp_path, {"run_cfg": bad})
    with pytest.raises(ValueError):
        diagnose.teacher_check(teacher, None, None, {"run_cfg": STUDENT}, tmp_path, {"run_cfg": STUDENT})
