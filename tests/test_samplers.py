"""Region sampler: the sampled histogram matches the spec (docs/05 M1 'Done when')."""

import jax
import numpy as np
import pytest

from drdiag.envs.samplers import BEYOND, COMMON, HOLE, RARE, RegionSampler

# The pilot placeholder from docs/03 §1 (configs/m1_friction_stock_net.json).
SPEC = {"train_range": [0.2, 1.2], "hole": [0.45, 0.55], "rare_band": [0.9, 1.0], "rho_rare": 0.05}
N = 400_000


@pytest.fixture(scope="module")
def sampler():
    return RegionSampler.from_config(SPEC)


@pytest.fixture(scope="module")
def samples(sampler):
    keys = jax.random.split(jax.random.PRNGKey(0), N)
    return np.asarray(jax.jit(jax.vmap(sampler.sample))(keys), dtype=np.float64)


def test_region_probabilities(sampler):
    # common length 0.8 at density 1, rare length 0.1 at density 0.05 -> rare = 0.005 / 0.805
    probs = sampler.region_probs()
    assert probs["rare"] == pytest.approx(0.005 / 0.805)
    assert probs["common"] == pytest.approx(0.8 / 0.805)
    assert probs["hole"] == 0.0 and probs["beyond"] == 0.0


def test_region_labels(sampler):
    assert [sampler.region_of(x) for x in (0.1, 0.3, 0.5, 0.95, 1.1, 1.3)] == [
        BEYOND, COMMON, HOLE, RARE, COMMON, BEYOND,
    ]


def test_samples_stay_in_range_and_out_of_hole(samples):
    assert samples.min() >= 0.2 and samples.max() <= 1.2
    assert not np.any((samples > 0.45) & (samples < 0.55))


def test_region_frequencies_match_spec(sampler, samples):
    labels = np.array([sampler.region_of(x) for x in samples[:50_000]])
    counts = np.bincount(labels, minlength=4)
    for region, p in ((COMMON, sampler.region_probs()["common"]), (RARE, sampler.region_probs()["rare"])):
        n = len(labels)
        sigma = np.sqrt(n * p * (1 - p))
        assert abs(counts[region] - n * p) < 5 * sigma, (region, counts[region], n * p)
    assert counts[HOLE] == 0 and counts[BEYOND] == 0


def test_histogram_matches_density(sampler, samples):
    # 0.025-wide bins over the range; every bin within 5 sigma of its expected count.
    edges = np.linspace(0.2, 1.2, 41)
    counts, _ = np.histogram(samples, bins=edges)
    centres = (edges[:-1] + edges[1:]) / 2
    expected = N * sampler.density(centres) * np.diff(edges)
    sigma = np.sqrt(np.maximum(expected, 1.0))
    assert np.all(np.abs(counts - expected) < 5 * sigma + 1)
    # Densities: common bins equal, rare bins at rho_rare x common, hole bins empty.
    common = sampler.density(np.array([0.3]))[0]
    assert sampler.density(np.array([0.95]))[0] == pytest.approx(0.05 * common)
    assert sampler.density(np.array([0.5]))[0] == 0.0


def test_deterministic_given_key(sampler):
    key = jax.random.PRNGKey(7)
    assert float(sampler.sample(key)) == float(sampler.sample(key))


@pytest.mark.parametrize(
    "bad",
    [
        {"train_range": [1.0, 0.2]},
        {"train_range": [0.2, 1.2], "hole": [0.1, 0.3]},  # hole not interior
        {"train_range": [0.2, 1.2], "hole": [0.2, 0.3]},  # hole touching the edge: no values below it
        {"train_range": [0.2, 1.2], "rare_band": [1.1, 1.3]},
        {"train_range": [0.2, 1.2], "hole": [0.45, 0.55], "rare_band": [0.5, 0.6]},  # overlap
        {"train_range": [0.2, 1.2], "rare_band": [0.9, 1.0], "rho_rare": 0.0},
    ],
)
def test_rejects_invalid_specs(bad):
    with pytest.raises(ValueError):
        RegionSampler.from_config(bad)
