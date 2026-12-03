"""Probes (drdiag.analysis.probes) on synthetic data, and activation recording on an untrained policy."""

import jax
import jax.numpy as jp
import numpy as np
import pandas as pd
import pytest
from brax.training.acme import running_statistics, specs
from mujoco_playground import registry
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from drdiag.analysis import probes, record
from drdiag.envs import go1
from drdiag.policies import mlp_history


def _episodes(n_ep=60, rows=40, seed=0):
    rng = np.random.default_rng(seed)
    values = rng.uniform(0, 10, n_ep)
    meta = pd.DataFrame(
        {
            "episode": np.repeat(np.arange(n_ep), rows),
            "value": np.repeat(values, rows),
            "step": np.tile(np.arange(rows), n_ep),
        }
    )
    meta["region"] = np.where(meta["value"] > 9.0, "beyond", np.where(meta["value"] < 3.0, "rare", "common"))
    return meta, rng


def test_ridge_path_matches_sklearn():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 12))
    y = x @ rng.normal(size=12) + rng.normal(size=200)
    xs = x - x.mean(axis=0)
    coefs, c0 = probes._ridge_path(xs, y, np.array([0.1, 10.0]))
    for c, a in zip(coefs, [0.1, 10.0]):
        ref = Ridge(alpha=a).fit(xs, y)
        np.testing.assert_allclose(c, ref.coef_, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(c0, ref.intercept_, rtol=1e-10)


def test_probe_recovers_planted_signal_and_raw_units():
    meta, rng = _episodes()
    v = meta["value"].to_numpy()
    x = np.column_stack([3.0 * v + 5.0 + rng.normal(0, 0.5, len(v)), rng.normal(0, 4.0, (len(v), 20))])
    fit = probes.fit_probe(x, v, meta["episode"].to_numpy())
    assert probes.r2(v, fit.oof) > 0.95
    # The raw-unit probe reproduces the standardized model on raw activations.
    assert probes.r2(v, fit.probe.predict(x)) > 0.95
    assert abs(fit.probe.w[0] - 1 / 3) < 0.02


def test_episode_split_blocks_memorization():
    # Features identify the episode but carry no information about the value. A probe that splits
    # by timestep can still "predict" the value by recognizing the episode; an episode split cannot.
    meta, rng = _episodes(n_ep=60, rows=40)
    v = meta["value"].to_numpy()
    ep_feat = rng.normal(size=(60, 100))
    x = ep_feat[meta["episode"].to_numpy()] + rng.normal(0, 0.05, (len(v), 100))
    fit = probes.fit_probe(x, v, meta["episode"].to_numpy())
    assert probes.r2(v, fit.oof) < 0.2
    # Control: a timestep split on the same data looks deceptively good.
    leaky = np.empty_like(v)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(x):
        leaky[te] = Ridge(alpha=1.0).fit(x[tr], v[tr]).predict(x[te])
    assert probes.r2(v, leaky) > 0.8


def test_shuffled_labels_keep_one_label_per_episode():
    meta, _ = _episodes()
    shuf = probes.shuffle_labels_by_episode(meta, seed=3)
    per_ep = pd.Series(shuf).groupby(meta["episode"]).nunique()
    assert (per_ep == 1).all()
    np.testing.assert_allclose(np.sort(np.unique(shuf)), np.sort(meta.groupby("episode")["value"].first()))


def test_probe_layers_table():
    meta, rng = _episodes()
    v = meta["value"].to_numpy()
    acts = {
        "h0": np.column_stack([v + rng.normal(0, 0.3, len(v)), rng.normal(size=(len(v), 8))]),
        "h1": rng.normal(size=(len(v), 9)),  # carries nothing
    }
    control = {k: rng.normal(size=a.shape) for k, a in acts.items()}
    table, fitted, preds = probes.probe_layers(acts, meta, control_acts=control)
    real = table[(table.control == "none") & (table.region == "all_in_range")].set_index("layer")
    assert real.loc["h0", "r2"] > 0.9 and real.loc["h1", "r2"] < 0.1
    shuf = table[(table.control == "shuffled") & (table.region == "all_in_range")].set_index("layer")
    rand = table[(table.control == "random_init") & (table.region == "all_in_range")].set_index("layer")
    assert shuf.loc["h0", "r2"] < 0.2 and rand.loc["h0", "r2"] < 0.2
    assert set(table.region) == {"all_in_range", "common", "rare", "beyond"}
    assert not table[table.region == "beyond"].held_out.any()
    assert set(fitted) == {"h0", "h1"} and preds["pred/h0"].notna().all()


def test_probe_save_load(tmp_path):
    p = {"h1": probes.Probe(w=np.arange(3.0), b=0.5, alpha=10.0)}
    probes.save_probes(tmp_path / "p.npz", p)
    q = probes.load_probes(tmp_path / "p.npz")
    np.testing.assert_array_equal(q["h1"].w, p["h1"].w)
    assert q["h1"].b == 0.5 and q["h1"].alpha == 10.0


def test_default_values_cover_regions():
    from drdiag.envs.samplers import RegionSampler

    s = RegionSampler(low=0.0, high=15.0, hole=(9.0, 11.0), rare=(12.0, 13.5))
    vals = record.default_values(s)
    regions = {record.REGIONS[s.region_of(v)] for v in vals}
    assert regions == {"common", "rare", "hole", "beyond"}
    assert min(vals) >= 0.0


@pytest.mark.slow
def test_record_activations_untrained_policy(tmp_path):
    run_cfg = {
        "run_name": "probe_test",
        "obs": {"strip_linvel": True, "history_len": 2},
        "fall": {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60},
        "domain_randomization": {"type": "payload_regions", "train_range": [0.0, 15.0], "hole": [9.0, 11.0]},
    }
    cfg = registry.get_default_config("Go1JoystickFlatTerrain")
    cfg.impl = "jax"
    env = go1.make_env("Go1JoystickFlatTerrain", cfg, run_cfg)
    networks = mlp_history.make_ppo_networks(
        env.observation_size,
        env.action_size,
        preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(32, 16),
        value_hidden_layer_sizes=(8,),
        value_obs_key="privileged_state",
    )
    key = jax.random.PRNGKey(0)
    spec = jax.tree_util.tree_map(
        lambda s: specs.Array(s, jp.float32), env.observation_size, is_leaf=lambda x: isinstance(x, tuple)
    )
    obs0 = jax.vmap(env.reset)(jax.random.split(key, 4)).obs
    normalizer = running_statistics.update(running_statistics.init_state(spec), obs0)
    params = (normalizer, networks.policy_network.init(key), networks.value_network.init(key))

    ds = record.record_activations(
        networks, params, run_cfg, env, values=[0.0, 10.0, 20.0], envs_per_value=3, seconds=2.0, stride=5, settle_s=0.2
    )
    assert set(ds.layers) == set(networks.policy_network.layers)
    n = len(ds.meta)
    assert n > 0 and all(a.shape[0] == n for a in ds.acts.values()) and ds.obs.shape == (n, 2 * 45)
    assert ds.acts["h0"].shape[1] == 32 and ds.acts["h1"].shape[1] == 16
    assert set(ds.meta.region) <= {"common", "hole", "beyond"}
    assert ds.meta.loc[ds.meta.value == 10.0, "region"].eq("hole").all()
    assert ds.meta.time_s.min() >= 0.2 and ds.meta.episode.nunique() <= 9
    assert ds.info["property"] == "payload" and ds.info["key"] == "payload_kg"

    # Rows describe what the policy computed: re-running the network on the recorded obs reproduces them.
    acts_again = networks.policy_network.apply_with_activations(params[0], params[1], {"state": jp.asarray(ds.obs)})[1]
    np.testing.assert_allclose(np.asarray(acts_again["h1"]), ds.acts["h1"], rtol=1e-5, atol=1e-5)

    ctrl = record.control_activations(networks, params, ds.obs, seed=5)
    assert ctrl["h1"].shape == ds.acts["h1"].shape and not np.allclose(ctrl["h1"], ds.acts["h1"])

    ds.save(tmp_path / "acts.npz")
    back = record.ActivationDataset.load(tmp_path / "acts.npz")
    np.testing.assert_array_equal(back.acts["h0"], ds.acts["h0"])
    pd.testing.assert_frame_equal(back.meta, ds.meta)
    assert back.info == ds.info


def test_mlp_probe_reads_a_nonlinear_code_that_linear_misses():
    meta, rng = _episodes(n_ep=80, rows=30)
    v = meta["value"].to_numpy()
    angle = 2 * np.pi * v / 10.0  # value stored on a circle: not linearly readable
    x = np.column_stack([np.cos(angle), np.sin(angle)]) + rng.normal(0, 0.02, (len(v), 2))
    x = np.column_stack([x, rng.normal(size=(len(v), 6))])
    groups = meta["episode"].to_numpy()
    lin = probes.r2(v, probes.fit_probe(x, v, groups).oof)
    oof, _ = probes.fit_mlp_probe(x, v, groups, cfg=probes.MLPProbeConfig(hidden=(64,), epochs=300, batch_size=128))
    mlp = probes.r2(v, oof)
    assert mlp > 0.85 and mlp > lin + 0.2, (lin, mlp)


def test_probe_layers_mlp_kind():
    meta, rng = _episodes(n_ep=40, rows=20)
    v = meta["value"].to_numpy()
    acts = {"h0": np.column_stack([v + rng.normal(0, 0.3, len(v)), rng.normal(size=(len(v), 4))])}
    cfg = probes.MLPProbeConfig(hidden=(32,), epochs=100, batch_size=128)
    table, fitted, preds = probes.probe_layers(acts, meta, kind="mlp", controls=("shuffled",), mlp_cfg=cfg)
    assert fitted == {} and set(table.control) == {"none", "shuffled"} and (table.probe == "mlp").all()
    real = table[(table.control == "none") & (table.region == "all_in_range")].r2.item()
    shuf = table[(table.control == "shuffled") & (table.region == "all_in_range")].r2.item()
    assert real > 0.9 and shuf < 0.3
    assert preds["pred/h0"].notna().all()


def test_nearly_dead_unit_does_not_blow_up_held_out_predictions():
    """A unit that is ~constant in most episodes and fires in one must not dominate the probe."""
    rng = np.random.default_rng(0)
    episodes, rows = 40, 20
    groups = np.repeat(np.arange(episodes), rows)
    y = np.repeat(rng.uniform(0.1, 0.8, episodes), rows)
    signal = y[:, None] + 0.05 * rng.normal(size=(len(y), 4))
    dead = 1e-6 * rng.normal(size=(len(y), 1))
    dead[groups == 7] = 0.5  # fires in one episode only
    x = np.hstack([signal, dead, rng.normal(size=(len(y), 5))])
    fit = probes.fit_probe(x, y, groups)
    assert probes.r2(y, fit.oof) > 0.9
    # Most units near-dead (the median std is tiny), a few of them firing in single episodes.
    many_dead = 1e-6 * rng.normal(size=(len(y), 200))
    for j in range(0, 200, 10):
        many_dead[groups == j % episodes, j] = 0.5
    fit = probes.fit_probe(np.hstack([signal, many_dead]), y, groups)
    assert probes.r2(y, fit.oof) > 0.9
    # A small but informative unit among normal-scale ones must still be usable.
    fit = probes.fit_probe(np.hstack([0.01 * signal, rng.normal(size=(len(y), 20))]), y, groups)
    assert probes.r2(y, fit.oof) > 0.9


def test_window_average_is_causal_and_per_episode():
    from drdiag.analysis.probes import window_average

    meta = pd.DataFrame({"episode": [1, 0, 0, 1, 0, 1], "step": [0, 20, 0, 10, 10, 20]})
    x = np.array([[100.0], [3.0], [1.0], [200.0], [2.0], [300.0]])
    out = window_average(x, meta, 2)[:, 0]
    # episode 0: steps 0, 10, 20 -> 1, 2, 3 ; episode 1: 100, 200, 300
    np.testing.assert_allclose(out, [100.0, 2.5, 1.0, 150.0, 1.5, 250.0])
    np.testing.assert_allclose(window_average(x, meta, 1), x)
    np.testing.assert_allclose(window_average(x, meta, 10)[:, 0], [100.0, 2.0, 1.0, 150.0, 1.5, 200.0])


def test_decodability_finds_a_slow_signal_only_with_windows():
    """A property under per-sample noise three times its spread is readable from window averages."""
    from drdiag.analysis.probes import MLPProbeConfig, decodability

    rng = np.random.default_rng(0)
    eps, steps = 60, 30
    value = np.repeat(rng.uniform(0.1, 0.4, eps), steps)
    meta = pd.DataFrame({"episode": np.repeat(np.arange(eps), steps), "step": np.tile(np.arange(steps) * 10, eps), "value": value})
    signal = (value - 0.25) / 0.09
    h = np.column_stack([signal + 3 * rng.normal(size=len(value)), rng.normal(size=(len(value), 7))])
    t = decodability({"h0": h}, meta, windows=(1, 30), mlp_windows=(30,), mlp_cfg=MLPProbeConfig(hidden=(16,), epochs=20))
    t = t.set_index(["probe", "window"])
    assert t.loc[("linear", 1), "r2"] < 0.15 < 0.4 < t.loc[("linear", 30), "r2"]
    assert abs(t.loc[("linear_shuffled", 30), "r2"]) < 0.2 or t.loc[("linear_shuffled", 30), "r2"] < 0
    assert ("mlp", 30) in t.index and ("mlp", 1) not in t.index
