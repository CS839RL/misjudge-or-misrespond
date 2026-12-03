"""Per-fall diagnosis (drdiag.analysis.diagnose) and the Stepper's patch slots, CPU, untrained policy."""

import jax
import jax.numpy as jp
import numpy as np
import pandas as pd
import pytest
from brax.training.acme import running_statistics, specs

from drdiag.analysis import diagnose, evaluate, record, replay
from drdiag.analysis.probes import Probe
from drdiag.envs import go1
from drdiag.policies import mlp_history
from drdiag.train import stock

RUN_CFG = {
    "run_name": "test_diag",
    "env_name": "Go1JoystickFlatTerrain",
    "env_overrides": {"impl": "jax"},
    "obs": {"strip_linvel": True, "history_len": 2},
    "fall": {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60},
    "domain_randomization": {
        "type": "friction_regions", "train_range": [0.2, 0.8], "hole": [0.32, 0.4], "rare_band": [0.2, 0.25], "rho_rare": 0.05,
    },
    "seed": 5,
}
LAYERS = ("input", "h0", "h1")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    env_cfg, _ = stock.resolve_configs(RUN_CFG)
    env = go1.make_env(RUN_CFG["env_name"], env_cfg, RUN_CFG)
    networks = mlp_history.make_ppo_networks(
        env.observation_size, env.action_size, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(32, 32), value_hidden_layer_sizes=(16,), value_obs_key="privileged_state",
    )
    spec = jax.tree_util.tree_map(
        lambda s: specs.Array(s, jp.float32), env.observation_size, is_leaf=lambda x: isinstance(x, tuple)
    )
    key = jax.random.PRNGKey(0)
    params = (running_statistics.init_state(spec), networks.policy_network.init(key), networks.value_network.init(key))
    record_ = {"run_cfg": RUN_CFG}
    out = tmp_path_factory.mktemp("diag")
    evaluate.evaluate(env, networks, params, record_, out, [0.05, 0.36, 0.8], 3, 2.0, [0.1, 0.3], batch_size=4)
    rng = np.random.default_rng(0)
    dims = {"input": 90, "h0": 32, "h1": 32}
    probes_by_layer = {l: Probe(w=rng.normal(size=d) / np.sqrt(d), b=0.5, alpha=1.0) for l, d in dims.items()}
    ood = diagnose.OODScorer({l: rng.normal(size=(400, d)) for l, d in dims.items()}, LAYERS)
    return env, networks, params, record_, out, probes_by_layer, ood


@pytest.mark.slow
def test_off_slot_is_a_bitwise_no_op(setup):
    """A slot with real probe data but its switches off must not change the trajectory."""
    env, networks, params, _, _, probes_by_layer, _ = setup
    prop = record.property_eval(RUN_CFG, env)
    policy = mlp_history.make_inference_fn(networks)(params, deterministic=True)
    stepper = replay.Stepper(prop.venv, env.unwrapped, policy)
    s0 = jax.jit(prop.venv.reset_at)(jax.random.split(jax.random.PRNGKey(1), 3), jp.asarray([0.3, 0.5, 0.7]))
    off = stepper.off(s0)
    armed = replay.set_reading(off, "h0", probes_by_layer["h0"].w, probes_by_layer["h0"].b, np.full(3, 9.0), np.zeros(3, bool))
    armed = replay.replace_layer(armed, "h1", np.ones((3, 32)), np.zeros(3, bool))
    a, _ = stepper.run(s0, 20)
    b, _ = stepper.run(s0, 20, armed)
    assert replay.bitwise_equal(a, b)[0]
    # Switched on, it does change the trajectory.
    on = replay.set_reading(off, "h0", probes_by_layer["h0"].w, probes_by_layer["h0"].b, np.full(3, 9.0), np.ones(3, bool))
    c, _ = stepper.run(s0, 20, on)
    assert not replay.bitwise_equal(a, c)[0]


@pytest.fixture(scope="module")
def outcomes(setup):
    env, networks, params, record_, out, probes_by_layer, ood = setup
    settings = diagnose.Settings(layers=LAYERS, n_random=2, extra_s=0.3)
    return diagnose.diagnose(env, networks, params, record_, out, probes_by_layer, settings, ood)


@pytest.mark.slow
def test_unpatched_replays_reproduce_every_fall(setup, outcomes):
    out = setup[4]
    none = outcomes[outcomes.condition == "none"]
    assert len(none) > 0 and none["reproduced"].all()
    assert len(none) == pd.read_parquet(out / "falls.parquet")["has_state"].sum()


@pytest.mark.slow
def test_variant_a_sets_the_reading_to_the_true_value(outcomes):
    a = outcomes[outcomes.condition == "A"]
    for layer in LAYERS:
        rows = a[a.layer == layer]
        np.testing.assert_allclose(rows[f"read/{layer}"], rows["value"], atol=1e-3)
    clamp = outcomes[outcomes.condition == "clamp"]
    assert len(clamp) > 0 and (clamp["region"] == "beyond").all()
    for layer in LAYERS:
        rows = clamp[clamp.layer == layer]
        np.testing.assert_allclose(rows[f"read/{layer}"], np.clip(rows["value"], 0.2, 0.8), atol=1e-3)
    assert (outcomes[outcomes.condition == "random"].groupby(["episode", "delta_s", "layer"]).size() == 2).all()
    assert outcomes["mahal/h0"].notna().any() and "mahal_p99/h0" in outcomes


@pytest.mark.slow
def test_meandiff_direction_shifts_by_beta(setup):
    """direction="meandiff" shifts by (θ − reading)·β. With β = w/‖w‖² the probe then reads θ exactly,
    the same end point as Variant A along a different parametrization; unpatched replays still reproduce."""
    env, networks, params, record_, out, probes_by_layer, ood = setup
    beta = {l: p.w / (p.w @ p.w) for l, p in probes_by_layer.items()}
    settings = diagnose.Settings(layers=("h0",), n_random=1, extra_s=0.3, direction="meandiff")
    res = diagnose.diagnose(env, networks, params, record_, out, probes_by_layer, settings, ood, meandiff=beta)
    assert (res["direction"] == "meandiff").all()
    assert res[res.condition == "none"]["reproduced"].all()
    a = res[(res.condition == "A") & (res.layer == "h0")]
    np.testing.assert_allclose(a["read/h0"], a["value"], atol=1e-3)
    with pytest.raises(ValueError):
        diagnose.diagnose(env, networks, params, record_, out, probes_by_layer, settings, ood)  # no β


@pytest.mark.slow
def test_labels_from_real_outcomes(outcomes):
    lab = diagnose.label(outcomes, "h0")
    assert len(lab) == (outcomes.condition == "none").sum()
    assert set(lab["label"]) <= {"MISJUDGMENT", "NONSPECIFIC", "SAVED_BY_CLAMPING", "A_FAILS"}
    shares = diagnose.label_shares(lab)
    assert (shares["falls"] > 0).all()


def test_label_rules():
    rows = []

    def add(ep, region, cond, fell, k=-1, reproduced=True, layer="h1"):
        rows.append({"run_id": "r", "episode": ep, "delta_s": 0.5, "property": "friction", "value": 0.1,
                     "region": region, "fall_time_s": 3.0, "state_file": "s", "condition": cond,
                     "layer": "none" if cond == "none" else layer, "k": k, "fell": fell,
                     "reproduced": reproduced if cond == "none" else False, "time_gained_s": 0.0})

    for ep, region, a_fell, rnd_fell, clamp_fell, repro in [
        (0, "rare", False, [True, True, True], None, True),     # misjudgment
        (1, "rare", False, [False, False, True], None, True),   # nonspecific
        (2, "beyond", True, [True, True, True], False, True),   # saved by clamping
        (3, "beyond", True, [True, True, True], True, True),    # A fails
        (4, "hole", False, [True, True, True], None, False),    # invalid wins
        (5, "beyond", True, [False, False, True], False, True), # clamp saves, but so do random nudges
    ]:
        add(ep, region, "none", True, reproduced=repro)
        add(ep, region, "A", a_fell)
        for k, f in enumerate(rnd_fell):
            add(ep, region, "random", f, k=k)
        if clamp_fell is not None:
            add(ep, region, "clamp", clamp_fell)
    lab = diagnose.label(pd.DataFrame(rows), "h1").set_index("episode")["label"]
    assert lab.to_dict() == {0: "MISJUDGMENT", 1: "NONSPECIFIC", 2: "SAVED_BY_CLAMPING", 3: "A_FAILS", 4: "INVALID", 5: "NONSPECIFIC"}


def _paired_outcomes(a_save_p, rnd_save_p, n=400, k=5, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for ep in range(n):
        base = {"run_id": "r", "episode": ep, "delta_s": 1.0, "region": "rare", "reproduced": True}
        rows.append({**base, "condition": "none", "layer": "none", "k": -1, "fell": True})
        rows.append({**base, "condition": "A", "layer": "h0", "k": -1, "fell": rng.random() >= a_save_p, "reproduced": False})
        for j in range(k):
            rows.append({**base, "condition": "random", "layer": "h0", "k": j, "fell": rng.random() >= rnd_save_p, "reproduced": False})
    return pd.DataFrame(rows)


def test_paired_saves_null_and_effect():
    null = diagnose.paired_saves(_paired_outcomes(0.4, 0.4)).iloc[0]
    assert null["falls"] == 400 and null["n_random"] == 5
    assert null["diff_lo"] < 0 < null["diff_hi"] and null["p_perm"] > 0.01
    # Chance MISJUDGMENT ≈ p·P(≤1 of 5) = 0.4·(0.6^5 + 5·0.4·0.6^4) ≈ 0.135; observed close to it.
    assert abs(null["misjudgment_chance"] - 0.135) < 0.03 and abs(null["misjudgment"] - null["misjudgment_chance"]) < 0.05
    eff = diagnose.paired_saves(_paired_outcomes(0.8, 0.2)).iloc[0]
    assert eff["diff_lo"] > 0.5 and eff["p_perm"] < 0.01 and eff["misjudgment"] > eff["misjudgment_chance"]
