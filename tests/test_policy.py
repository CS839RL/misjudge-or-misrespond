"""MLP-H policy network: drop-in for Brax's PPO policy, activations, interventions (docs/03 §2)."""

import jax
import jax.numpy as jp
import numpy as np
import pytest
from brax.training import networks as brax_networks
from brax.training.acme import running_statistics, specs
from brax.training.agents.ppo import networks as brax_ppo

from drdiag.policies import interventions as iv
from drdiag.policies import mlp_history

OBS_SIZE = {"state": (45 * 3,), "privileged_state": (123,)}
NET_KW = dict(
    policy_hidden_layer_sizes=(64, 32, 16),
    value_hidden_layer_sizes=(32, 32),
    policy_obs_key="state",
    value_obs_key="privileged_state",
)
N = 16


def _same(a, b) -> bool:
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    return len(la) == len(lb) and all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(la, lb))


@pytest.fixture(scope="module")
def setup():
    norm = running_statistics.normalize
    stock = brax_ppo.make_ppo_networks(OBS_SIZE, 12, preprocess_observations_fn=norm, **NET_KW)
    ours = mlp_history.make_ppo_networks(OBS_SIZE, 12, preprocess_observations_fn=norm, **NET_KW)
    key = jax.random.PRNGKey(0)
    spec = jax.tree_util.tree_map(
        lambda s: specs.Array(s, jp.float32), OBS_SIZE, is_leaf=lambda x: isinstance(x, tuple)
    )
    k1, k2, k3 = jax.random.split(key, 3)
    obs = {"state": 2.0 * jax.random.normal(k1, (N, 135)) + 0.5, "privileged_state": jax.random.normal(k2, (N, 123))}
    normalizer = running_statistics.update(running_statistics.init_state(spec), obs)  # non-trivial mean/std
    params = (normalizer, stock.policy_network.init(k3), stock.value_network.init(k3))
    return stock, ours, params, obs


def test_same_params_as_brax(setup):
    stock, ours, _, _ = setup
    key = jax.random.PRNGKey(42)
    assert _same(stock.policy_network.init(key), ours.policy_network.init(key))
    assert ours.value_network is not stock.value_network  # built by Brax, same config
    assert _same(stock.value_network.init(key), ours.value_network.init(key))


def test_outputs_and_gradients_bit_identical_to_brax(setup):
    stock, ours, params, obs = setup
    norm, pol = params[0], params[1]
    la = jax.jit(stock.policy_network.apply)(norm, pol, obs)
    lb = jax.jit(ours.policy_network.apply)(norm, pol, obs)
    assert _same(la, lb)

    # What PPO differentiates: log-prob of sampled raw actions through the policy apply.
    dist = stock.parametric_action_distribution
    raw = dist.sample_no_postprocessing(la, jax.random.PRNGKey(3))

    def loss(net):
        return lambda p: dist.log_prob(net.policy_network.apply(norm, p, obs), raw).sum()

    assert _same(jax.jit(jax.grad(loss(stock)))(pol), jax.jit(jax.grad(loss(ours)))(pol))


@pytest.mark.parametrize("deterministic", [True, False])
def test_actions_bit_identical_to_brax_inference(setup, deterministic):
    stock, ours, params, obs = setup
    key = jax.random.PRNGKey(11)
    a_stock, _ = jax.jit(brax_ppo.make_inference_fn(stock)(params, deterministic=deterministic))(obs, key)
    a_ours, extras = jax.jit(mlp_history.make_inference_fn(ours)(params, deterministic=deterministic))(obs, key)
    assert _same(a_stock, a_ours)
    action, acts = jax.jit(lambda o: mlp_history.forward(ours, params, o))(obs)
    if deterministic:
        assert _same(action, a_ours)
    assert set(extras["activations"]) == set(acts) == {"input", "h0", "h1", "h2", "logits"}


def test_activations(setup):
    _, ours, params, obs = setup
    logits, acts = ours.policy_network.apply_with_activations(params[0], params[1], obs)
    assert ours.policy_network.layers == ("input", "h0", "h1", "h2", "logits")
    assert {k: v.shape for k, v in acts.items()} == {
        "input": (N, 135), "h0": (N, 64), "h1": (N, 32), "h2": (N, 16), "logits": (N, 24)
    }
    assert _same(acts["logits"], logits)
    # "input" is the normalised obs, i.e. what Brax feeds its first layer.
    expected = running_statistics.normalize(obs["state"], brax_networks.normalizer_select(params[0], "state"))
    assert _same(acts["input"], expected)


@pytest.mark.parametrize("layer", ["input", "h0", "h1", "h2", "logits"])
def test_noop_intervention_is_bit_identical(setup, layer):
    _, ours, params, obs = setup
    apply = jax.jit(ours.policy_network.apply_with_activations)
    logits, acts = apply(params[0], params[1], obs)
    patched, _ = apply(params[0], params[1], obs, iv.replace(layer, acts[layer]))
    assert _same(logits, patched)


def test_intervention_changes_downstream_only(setup):
    _, ours, params, obs = setup
    apply = jax.jit(ours.policy_network.apply_with_activations)
    logits, acts = apply(params[0], params[1], obs)
    patched, acts_p = apply(params[0], params[1], obs, iv.replace("h1", jp.zeros_like(acts["h1"])))
    assert _same(acts_p["h0"], acts["h0"])
    assert not np.any(np.asarray(acts_p["h1"]))
    assert not np.allclose(np.asarray(patched), np.asarray(logits))


def test_set_along_makes_probe_read_target(setup):
    _, ours, params, obs = setup
    apply = jax.jit(ours.policy_network.apply_with_activations)
    _, acts = apply(params[0], params[1], obs)
    h = np.asarray(acts["h1"])
    w = np.asarray(jax.random.normal(jax.random.PRNGKey(5), (h.shape[1],)))
    b, target = 0.3, np.linspace(0.1, 1.5, N, dtype=np.float32)
    _, acts_p = apply(params[0], params[1], obs, iv.set_along("h1", w, b, target))
    h_p = np.asarray(acts_p["h1"])
    np.testing.assert_allclose(h_p @ w + b, target, rtol=1e-5, atol=1e-5)
    u = w / np.linalg.norm(w)  # the part orthogonal to w is untouched
    np.testing.assert_allclose(h_p - np.outer(h_p @ u, u), h - np.outer(h @ u, u), atol=1e-5)


def test_swap_component_takes_donor_component(setup):
    _, ours, params, obs = setup
    apply = jax.jit(ours.policy_network.apply_with_activations)
    _, acts = apply(params[0], params[1], obs)
    h = np.asarray(acts["h2"])
    donor = h[::-1].copy()
    u = np.asarray(jax.random.normal(jax.random.PRNGKey(6), (h.shape[1],)))
    u = u / np.linalg.norm(u)
    _, acts_p = apply(params[0], params[1], obs, iv.swap_component("h2", u, donor))
    h_p = np.asarray(acts_p["h2"])
    np.testing.assert_allclose(h_p @ u, donor @ u, atol=1e-5)
    np.testing.assert_allclose(h_p - np.outer(h_p @ u, u), h - np.outer(h @ u, u), atol=1e-5)


def test_bad_interventions_are_refused(setup):
    _, ours, params, obs = setup
    with pytest.raises(ValueError, match="unknown layer"):
        ours.policy_network.apply(params[0], params[1], obs, iv.replace("hidden_1", jp.zeros((N, 32))))
    with pytest.raises(ValueError, match="shape"):
        ours.policy_network.apply(params[0], params[1], obs, iv.replace("h1", jp.zeros((N, 31))))
    with pytest.raises(ValueError, match="per-step"):
        ours.policy_network.apply(params[0], params[1], obs, iv.replace("h1", jp.zeros((5, N, 32)), per_step=True))


def test_per_step_slicing():
    patch = iv.replace("h0", jp.arange(12.0).reshape(3, 2, 2), per_step=True)
    assert _same(patch.at(1).args, jp.array([[4.0, 5.0], [6.0, 7.0]]))
    assert not patch.at(1).per_step
    static = iv.replace("h0", jp.ones((2, 2)))
    assert static.at(5) is static
