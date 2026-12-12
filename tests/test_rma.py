"""RMA teacher / student (drdiag.policies.rma) and the privileged obs slot (drdiag.envs.go1), CPU."""

import jax
import jax.numpy as jp
import numpy as np
import pytest
from brax.training.acme import running_statistics, specs

from drdiag.analysis import replay
from drdiag.envs import friction, go1
from drdiag.envs.samplers import RegionSampler
from drdiag.policies import interventions as iv
from drdiag.policies import mlp_history, rma
from drdiag.train import stock

RUN_CFG = {
    "run_name": "test_rma_teacher",
    "env_name": "Go1JoystickFlatTerrain",
    "env_overrides": {"impl": "jax"},
    "obs": {"strip_linvel": True, "history_len": 3, "privileged": True},
    "ppo_overrides": {"network_factory": {"policy_kind": "rma_teacher"}},  # RMA run: obs["mu"] slot (go1.privileged_mode)
    "fall": {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60},
    "domain_randomization": {
        "type": "friction_regions", "train_range": [0.2, 0.8], "hole": [0.32, 0.4], "rare_band": [0.2, 0.25], "rho_rare": 0.05,
    },
    "seed": 0,
}
SIZES = dict(policy_hidden_layer_sizes=(16, 16), value_hidden_layer_sizes=(8,), value_obs_key="privileged_state",
             frame_size=45, adapt_hidden_layer_sizes=(12,))


@pytest.fixture(scope="module")
def env():
    env_cfg, _ = stock.resolve_configs(RUN_CFG)
    return go1.make_env(RUN_CFG["env_name"], env_cfg, RUN_CFG)


def _sampler():
    return RegionSampler.from_config(RUN_CFG["domain_randomization"])


def test_privileged_slot_tracks_the_value(env):
    assert env.observation_size[go1.PRIV_KEY] == (1,)
    venv = friction.wrap_for_training(env, _sampler(), episode_length=8)
    s = jax.jit(venv.reset)(jax.random.split(jax.random.PRNGKey(0), 4))
    same = lambda s: np.allclose(np.asarray(s.obs[go1.PRIV_KEY][:, 0]), np.asarray(s.info[friction.MU_KEY]))  # noqa: E731
    assert same(s)
    step = jax.jit(venv.step)
    resets = 0
    for _ in range(20):  # through auto-resets, where the cached first obs carries the old value
        s = step(s, jp.zeros((4, 12)))
        resets += int(np.asarray(s.done).sum())
        assert same(s)
    assert resets > 0
    ev = friction.FrictionVmapWrapper(env, _sampler())
    s = jax.jit(ev.reset_at)(jax.random.split(jax.random.PRNGKey(1), 2), jp.array([0.1, 0.9]))
    np.testing.assert_allclose(np.asarray(s.obs[go1.PRIV_KEY][:, 0]), [0.1, 0.9])


@pytest.fixture(scope="module")
def nets(env):
    norm = running_statistics.normalize
    teacher = mlp_history.make_ppo_networks(env.observation_size, env.action_size, norm, policy_kind="rma_teacher", **SIZES)
    student = mlp_history.make_ppo_networks(env.observation_size, env.action_size, norm, policy_kind="rma_student", **SIZES)
    ev = friction.FrictionVmapWrapper(env, _sampler())
    mus = jp.array([0.1, 0.3, 0.5, 0.9])
    s = jax.jit(ev.reset_at)(jax.random.split(jax.random.PRNGKey(2), 4), mus)
    for _ in range(3):
        s = jax.jit(ev.step)(s, 0.3 * jax.random.normal(jax.random.PRNGKey(_), (4, 12)))
    spec = jax.tree_util.tree_map(lambda x: specs.Array(x.shape[1:], jp.float32), s.obs)
    normalizer = running_statistics.update(running_statistics.init_state(spec), s.obs)  # non-trivial mean / std
    k = jax.random.PRNGKey(3)
    t_policy = teacher.policy_network.init(k)
    adapt = {"params": student.policy_network.init(k)["params"]["adapt"]}
    s_policy = rma.student_params(t_policy, adapt)
    return teacher, student, normalizer, t_policy, s_policy, s, mus


def test_student_layers(nets):
    _, student, *_ = nets
    assert student.policy_network.layers == ("a0", "z", "input", "h0", "h1", "logits")
    assert student.policy_network.estimate_layer == "z"


def test_student_with_true_estimate_acts_like_the_teacher(nets):
    teacher, student, normalizer, t_policy, s_policy, s, mus = nets
    t_act, _ = mlp_history.forward(teacher, (normalizer, t_policy), s.obs)
    swap = iv.replace("z", mus[:, None])
    s_act, acts = mlp_history.forward(student, (normalizer, s_policy), s.obs, swap)
    np.testing.assert_allclose(np.asarray(s_act), np.asarray(t_act), atol=1e-6)
    np.testing.assert_allclose(np.asarray(acts["z"][:, 0]), np.asarray(mus))
    # The Stepper's slot with w = 1, b = 0 (Variant A on "z") is the same swap.
    slot = replay.off_slot(4, 1)
    slot = replay.set_reading({"z": slot}, "z", np.ones(1), 0.0, mus, np.ones(4, bool))["z"]
    s_act2, _ = mlp_history.forward(student, (normalizer, s_policy), s.obs,
                                    (iv.Intervention(layer="z", fn=replay._slot, args=slot),))
    np.testing.assert_allclose(np.asarray(s_act2), np.asarray(t_act), atol=1e-5)


def test_student_never_reads_the_true_value(nets):
    _, student, normalizer, _, s_policy, s, _ = nets
    a, _ = mlp_history.forward(student, (normalizer, s_policy), s.obs)
    obs = dict(s.obs)
    obs[go1.PRIV_KEY] = obs[go1.PRIV_KEY] + 5.0
    b, _ = mlp_history.forward(student, (normalizer, s_policy), obs)
    assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    # ... while the teacher does.
    teacher, _, _, t_policy, *_ = nets
    ta, _ = mlp_history.forward(teacher, (normalizer, t_policy), s.obs)
    tb, _ = mlp_history.forward(teacher, (normalizer, t_policy), obs)
    assert not np.allclose(np.asarray(ta), np.asarray(tb))


@pytest.mark.parametrize("dr", [
    {"type": "payload_regions", "train_range": [0.0, 15.0], "hole": [9.0, 11.0], "rare_band": [12.0, 13.5], "rho_rare": 0.05},
    {"type": "motor_regions", "train_range": [0.45, 1.1], "hole": [0.6, 0.7], "rare_band": [0.45, 0.5], "rho_rare": 0.05},
])
def test_privileged_slot_tracks_payload_and_motor(dr):
    from drdiag.envs import property_dr

    cfg = {**RUN_CFG, "domain_randomization": dr}
    env_cfg, _ = stock.resolve_configs(cfg)
    env = go1.make_env(cfg["env_name"], env_cfg, cfg)
    spec = property_dr.spec_for(dr, env.mj_model)
    assert go1.property_info_key(cfg, env) == spec.key
    venv = property_dr.wrap_for_training_from_config(env, dr, episode_length=8)
    s = jax.jit(venv.reset)(jax.random.split(jax.random.PRNGKey(0), 4))
    same = lambda s: np.allclose(np.asarray(s.obs[go1.PRIV_KEY][:, 0]), np.asarray(s.info[spec.key]))  # noqa: E731
    assert same(s)
    step = jax.jit(venv.step)
    resets = 0
    for _ in range(12):
        s = step(s, jp.zeros((4, 12)))
        resets += int(np.asarray(s.done).sum())
        assert same(s)
    assert resets > 0


def test_estimate_offset_slot_adds_a_constant(nets):
    """evaluate(layer_offset=("z", c)): the slot with zero weight and target c gives z -> z + c."""
    _, student, normalizer, _, s_policy, s, _ = nets
    _, acts0 = mlp_history.forward(student, (normalizer, s_policy), s.obs)
    c = -0.1
    slot = replay.set_reading({"z": replay.off_slot(4, 1)}, "z", np.zeros(1), 0.0, np.full(4, c), np.ones(4, bool),
                              u=np.ones(1), scale=1.0)["z"]
    a1, acts1 = mlp_history.forward(student, (normalizer, s_policy), s.obs,
                                    (iv.Intervention(layer="z", fn=replay._slot, args=slot),))
    np.testing.assert_allclose(np.asarray(acts1["z"]), np.asarray(acts0["z"]) + c, atol=1e-6)
    a2, _ = mlp_history.forward(student, (normalizer, s_policy), s.obs, iv.replace("z", acts0["z"] + c))
    np.testing.assert_allclose(np.asarray(a1), np.asarray(a2), atol=1e-5)


def test_privileged_modes_keep_rma_slot_and_mlp_teacher_layout_apart():
    """The two privileged-obs layouts (merge of amogh/m4-friction and himil/donor): RMA runs get obs["mu"] and
    an untouched actor history; MLP teachers get the value appended to the actor obs and no obs["mu"]."""
    from drdiag.envs import property_dr

    dr = {"type": "payload_regions", "train_range": [0.0, 15.0], "hole": [9.0, 11.0], "rare_band": [12.0, 13.5],
          "rho_rare": 0.05}
    rma_cfg = {**RUN_CFG, "domain_randomization": dr}
    mlp_teacher = {k: v for k, v in rma_cfg.items() if k != "ppo_overrides"}
    plain = {**mlp_teacher, "obs": {"strip_linvel": True, "history_len": 3}}
    assert go1.privileged_mode(rma_cfg) == "slot" and go1.privileged_key(rma_cfg) is None
    assert go1.privileged_mode(mlp_teacher) == "append" and go1.privileged_key(mlp_teacher) == "payload_kg"
    assert go1.privileged_mode(plain) is None
    student = {**rma_cfg, "ppo_overrides": {"network_factory": {"policy_kind": "rma_student"}}}
    assert go1.privileged_mode(student) == "slot"

    widths = {}
    for name, cfg in (("slot", rma_cfg), ("append", mlp_teacher), ("plain", plain)):
        env_cfg, _ = stock.resolve_configs(cfg)
        env = go1.make_env(cfg["env_name"], env_cfg, cfg)
        venv = property_dr.wrap_for_training_from_config(env, dr, episode_length=8)
        s = jax.jit(venv.reset)(jax.random.split(jax.random.PRNGKey(0), 4))
        step = jax.jit(venv.step)
        for _ in range(12):  # through auto-resets
            s = step(s, jp.zeros((4, 12)))
        value = np.asarray(s.info["payload_kg"])
        widths[name] = s.obs["state"].shape[-1]
        if name == "slot":
            np.testing.assert_allclose(np.asarray(s.obs[go1.PRIV_KEY][:, 0]), value)
        else:
            assert go1.PRIV_KEY not in s.obs
        if name == "append":
            np.testing.assert_allclose(np.asarray(s.obs["state"][:, -1]), value)
    assert widths["slot"] == widths["plain"] == 3 * 45
    assert widths["append"] == 3 * 45 + 1
