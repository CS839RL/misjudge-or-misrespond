"""Variant B and the whole-layer transport (CPU, untrained payload policy)."""

import numpy as np
import pandas as pd
import pytest

from drdiag.analysis import diagnose, evaluate
from drdiag.analysis.probes import Probe
from drdiag.envs.samplers import RegionSampler
from test_teacher import STUDENT, _env, _untrained

STUDENT_RARE = {**STUDENT, "domain_randomization": {**STUDENT["domain_randomization"], "rare_band": [12.0, 13.5]}}


def test_neighbours_are_band_edges():
    s = RegionSampler(0.0, 15.0, hole=(9.0, 11.0), rare=(12.0, 13.5))
    lo, hi = diagnose.neighbours(np.array(["hole", "rare", "common", "beyond"]), s)
    np.testing.assert_array_equal(lo[:2], [9.0, 12.0])
    np.testing.assert_array_equal(hi[:2], [11.0, 13.5])
    assert np.isnan(lo[2:]).all() and np.isnan(hi[2:]).all()


def test_value_means_interpolate_and_transport():
    grid = np.array([0.0, 10.0])
    means = {"h0": np.array([[0.0, 0.0], [10.0, 20.0]])}
    vm = diagnose.ValueMeans(grid, means)
    np.testing.assert_allclose(vm.mean_at("h0", [5.0, 30.0]), [[5.0, 10.0], [10.0, 20.0]])
    probe = Probe(w=np.array([1.0, 0.0]), b=0.0, alpha=1.0)  # reads unit 0, which is the value
    np.testing.assert_allclose(vm.reading_at("h0", probe, [2.5]), [2.5])
    # A robot whose layer reads 2 moved to target 8: the whole layer moves by μ(8) − μ(2) = (6, 12).
    h = np.array([[2.0, 7.0]], np.float32)
    out = diagnose._transport(h, np.array([1.0, 0.0], np.float32), np.float32(0.0), grid.astype(np.float32),
                              means["h0"].astype(np.float32), vm.mean_at("h0", [8.0]).astype(np.float32))
    np.testing.assert_allclose(np.asarray(out), [[8.0, 19.0]], rtol=1e-6)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    env = _env(STUDENT_RARE)
    networks, params = _untrained(env)
    out = tmp_path_factory.mktemp("donor")
    evaluate.evaluate(env, networks, params, {"run_cfg": STUDENT_RARE}, out, [0.0, 10.0, 12.75, 25.0], 3, 2.0, [0.2],
                      batch_size=4)
    rng = np.random.default_rng(0)
    probe = Probe(w=rng.normal(size=32) / np.sqrt(32), b=5.0, alpha=1.0)
    return env, networks, params, out, probe


@pytest.mark.slow
def test_whole_layer_with_flat_means_is_a_bitwise_no_op(setup):
    """μ = 0 at every value -> the transport adds exactly 0 -> the two-pass replay reproduces the fall.
    (A constant μ ≠ 0 is not exact: interpolating it in float32 rounds, and the gait amplifies it.)"""
    env, networks, params, out, probe = setup
    flat = diagnose.ValueMeans(np.array([0.0, 20.0]), {"h0": np.zeros((2, 32))})
    settings = diagnose.Settings(layers=("h0",), conditions=("whole",), extra_s=0.3)
    res = diagnose.diagnose(env, networks, params, {"run_cfg": STUDENT_RARE}, out, {"h0": probe}, settings,
                            value_means=flat)
    none, whole = (res[res.condition == c].set_index(["episode", "delta_s"]) for c in ("none", "whole"))
    assert none["reproduced"].all() and len(whole) == len(none) > 0
    np.testing.assert_array_equal(whole["replay_fall_index"].reindex(none.index), none["replay_fall_index"])


@pytest.mark.slow
def test_b_and_whole_rows_and_full_labels(setup):
    env, networks, params, out, probe = setup
    rng = np.random.default_rng(1)
    vm = diagnose.ValueMeans(np.array([0.0, 7.5, 15.0, 25.0]), {"h0": rng.normal(size=(4, 32))})
    base = diagnose.Settings(layers=("h0",), n_random=2, extra_s=0.3)
    outcomes = diagnose.diagnose(env, networks, params, {"run_cfg": STUDENT_RARE}, out, {"h0": probe}, base)
    extra = diagnose.diagnose(env, networks, params, {"run_cfg": STUDENT_RARE}, out, {"h0": probe},
                              diagnose.Settings(layers=("h0",), conditions=("B", "whole"), extra_s=0.3),
                              value_means=vm)
    regions = extra[extra.condition == "none"].set_index("episode")["region"]
    b = extra[extra.condition.str.startswith("B_")]
    assert len(b) > 0 and set(b["region"]) <= {"hole", "rare"}
    assert set(b.loc[b.condition == "B_lower", "donor_value"]) <= {9.0, 12.0}
    assert len(extra[extra.condition == "whole"]) == len(regions)

    allowed = {"INVALID", "MISJUDGMENT", "NONSPECIFIC", "SAVED_BY_CLAMPING", "MISRESPONSE_SUBSTITUTE",
               "MISJUDGMENT_WHOLE_LAYER", "A_B_WHOLE_FAIL"}
    lab = diagnose.label(outcomes, "h0", extra=extra)
    assert set(lab["label"]) <= allowed and "A_FAILS" not in set(lab["label"])
    # No B/whole save -> A_B_WHOLE_FAIL; nothing A already settled changes.
    plain = diagnose.label(outcomes, "h0")
    settled = plain["label"] != "A_FAILS"
    assert (lab.loc[settled, "label"] == plain.loc[settled, "label"]).all()
    fails = ~settled & ~lab["B_survived"].fillna(False).astype(bool) & ~lab["whole_survived"].astype(bool)
    assert (lab.loc[fails, "label"] == "A_B_WHOLE_FAIL").all()
    # With a teacher, the all-fail rows split by the teacher.
    teacher = lab[["run_id", "episode", "delta_s"]].assign(fell=np.arange(len(lab)) % 2 == 0)
    full = diagnose.label(outcomes, "h0", teacher=teacher, extra=extra)
    assert set(full.loc[fails, "label"]) <= {"UNRECOVERABLE", "MISRESPONSE"}
    pd.testing.assert_series_equal(full.loc[~fails, "label"], lab.loc[~fails, "label"])
