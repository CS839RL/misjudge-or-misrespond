"""Probe-direction patching (drdiag.analysis.patching)."""

import jax
import jax.numpy as jp
import numpy as np
import pandas as pd
import pytest
from brax.training.acme import running_statistics, specs
from mujoco_playground import registry

from drdiag.analysis import patching
from drdiag.analysis.probes import Probe
from drdiag.envs import go1
from drdiag.policies import interventions as iv
from drdiag.policies import mlp_history


def test_shift_along_probe_equals_set_along_and_sets_reading():
    rng = np.random.default_rng(0)
    h = jp.asarray(rng.normal(size=(5, 7)), jp.float32)
    probe = Probe(w=rng.normal(size=7), b=0.3, alpha=1.0)
    target = jp.asarray([0.0, 1.0, -2.0, 5.0, 3.0])
    u = np.tile(probe.w / np.linalg.norm(probe.w), (5, 1))
    ours = patching.shift_intervention("h0", probe, target, u, np.ones(5))
    ref = iv.set_along("h0", probe.w, probe.b, target)
    out = ours.fn(h, ours.args)
    np.testing.assert_allclose(np.asarray(out), np.asarray(ref.fn(h, ref.args)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(out @ jp.asarray(probe.w, jp.float32) + probe.b), np.asarray(target), atol=1e-4)
    # on = 0 is an exact no-op.
    off = patching.shift_intervention("h0", probe, target, u, np.zeros(5))
    assert np.asarray(off.fn(h, off.args)).tobytes() == np.asarray(h).tobytes()


def test_random_direction_moves_by_matched_amount():
    rng = np.random.default_rng(1)
    h = jp.asarray(rng.normal(size=(4, 9)), jp.float32)
    probe = Probe(w=rng.normal(size=9), b=0.0, alpha=1.0)
    target = jp.full((4,), 2.0)
    u = patching.random_units(9, 4, seed=3)
    out = patching.shift_intervention("h0", probe, target, u, np.ones(4))
    moved = np.linalg.norm(np.asarray(out.fn(h, out.args) - h), axis=1)
    expected = np.abs(2.0 - np.asarray(h @ jp.asarray(probe.w, jp.float32))) / np.linalg.norm(probe.w)
    np.testing.assert_allclose(moved, expected, rtol=1e-4)


def test_effects_projection():
    envs = np.arange(4)
    rows = []

    def add(kind, layer, k, rec, tgt, height, a0):
        for e in envs:
            row = {f: 0.0 for f in patching.GAIT_FEATURES}
            row.update(height=height + 0.01 * e, a0=a0, fell=False, env=e, kind=kind, layer=layer, k=k,
                       recipient=rec, target=tgt)
            rows.append(row)

    add("none", "none", -1, 3.0, np.nan, height=0.30, a0=0.0)  # base at 3
    add("none", "none", -1, 9.0, np.nan, height=0.26, a0=1.0)  # ref at 9
    add("probe", "h0", -1, 3.0, 9.0, height=0.26, a0=1.0)  # moves all the way
    add("random", "h0", 0, 3.0, 9.0, height=0.30, a0=0.0)  # no change
    add("random", "h0", 1, 3.0, 9.0, height=0.28, a0=0.5)  # half way
    eff = patching.effects(pd.DataFrame(rows)).set_index(["kind", "k"])
    assert eff.loc[("probe", -1), "gait_effect"] == pytest.approx(1.0)
    assert eff.loc[("probe", -1), "action_effect"] == pytest.approx(1.0)
    assert eff.loc[("random", 0), "gait_effect"] == pytest.approx(0.0)
    assert eff.loc[("random", 1), "action_effect"] == pytest.approx(0.5)
    summ = patching.summarize(eff.reset_index())
    assert summ.loc[0, "gait_effect"] == pytest.approx(1.0) and summ.loc[0, "random_mean_gait_effect"] == pytest.approx(0.25)


@pytest.mark.slow
def test_run_patching_untrained_policy():
    run_cfg = {
        "run_name": "patch_test",
        "obs": {"strip_linvel": True, "history_len": 2},
        "fall": {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60},
        "domain_randomization": {"type": "payload_regions", "train_range": [0.0, 15.0]},
    }
    cfg = registry.get_default_config("Go1JoystickFlatTerrain")
    cfg.impl = "jax"
    env = go1.make_env("Go1JoystickFlatTerrain", cfg, run_cfg)
    networks = mlp_history.make_ppo_networks(
        env.observation_size, env.action_size, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(16, 8), value_hidden_layer_sizes=(8,), value_obs_key="privileged_state",
    )
    key = jax.random.PRNGKey(0)
    spec = jax.tree_util.tree_map(
        lambda s: specs.Array(s, jp.float32), env.observation_size, is_leaf=lambda x: isinstance(x, tuple)
    )
    normalizer = running_statistics.update(running_statistics.init_state(spec), jax.vmap(env.reset)(jax.random.split(key, 4)).obs)
    params = (normalizer, networks.policy_network.init(key), networks.value_network.init(key))
    rng = np.random.default_rng(0)
    probes_by_layer = {
        l: Probe(w=rng.normal(size=d), b=1.0, alpha=1.0) for l, d in (("input", 90), ("h0", 16), ("h1", 8), ("logits", 24))
    }
    grid = patching.PatchGrid(layers=("h0",), recipients=(2.0,), targets=(0.0, 6.0), n_random=2, envs=3,
                              seconds=0.6, settle_s=0.1)
    eps = patching.run_patching(networks, params, run_cfg, env, probes_by_layer, grid)
    # references at 0, 2, 6 + h0 × (1 probe + 2 random) × 2 targets, 3 envs each
    assert len(eps) == 3 * 3 + 3 * 2 * 3
    probe_rows = eps[(eps.kind == "probe") & ~eps.fell]
    np.testing.assert_allclose(probe_rows["read/h0"], probe_rows["target"], atol=1e-3)
    eff = patching.effects(eps)
    assert set(eff.kind) == {"probe", "random"} and len(eff) == 2 * 3
