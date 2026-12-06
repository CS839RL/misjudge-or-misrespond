"""MLP-H policy for Brax PPO that exposes every activation and takes an intervention (docs/03 §2).

The input is the stacked history the env already provides (`drdiag.envs.go1.ActorObsWrapper`),
so the network itself is a plain MLP. It is a drop-in replacement for Brax's PPO policy network:
same layer names (`hidden_i`), same initialisers, same parameter tree, same preprocessing
(observation normaliser) and same action distribution (tanh-normal). With no intervention its
outputs, gradients and initial parameters are bit-identical to Brax's (tests/test_policy.py), so
policies trained with stock Brax networks (e.g. the M0 run) load into it unchanged.

Layers, in forward order (names used by interventions, probes and recorded datasets):
  "input"   normalised observation (what the first Dense layer reads)
  "h0".."hK" hidden activations after the nonlinearity (K+1 = number of hidden layers)
  "logits"  output: tanh-normal loc (first 12) and pre-softplus scale (last 12)
An intervention on a layer replaces that activation before the next layer reads it.
"""

import dataclasses
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jp
from brax.training import networks as brax_networks
from brax.training import types
from brax.training.agents.ppo import networks as ppo_networks
from flax import linen

from drdiag.policies import interventions as iv


def layer_names(num_hidden: int) -> tuple[str, ...]:
    return ("input", *(f"h{i}" for i in range(num_hidden)), "logits")


class ActivationMLP(linen.Module):
    """Brax's `networks.MLP` (activate_final=False, no layer norm) plus activations and interventions."""

    layer_sizes: Sequence[int]  # hidden sizes + output size
    activation: Callable = linen.swish
    kernel_init: Callable = jax.nn.initializers.lecun_uniform()
    bias: bool = True

    @linen.compact
    def __call__(self, x: jp.ndarray, intervention: iv.Interventions = None) -> tuple[jp.ndarray, dict]:
        ivs = iv.as_tuple(intervention)
        names = layer_names(len(self.layer_sizes) - 1)
        iv.check_layers(ivs, names)
        acts = {}
        hidden = iv.apply_at(ivs, "input", x)
        acts["input"] = hidden
        for i, size in enumerate(self.layer_sizes):
            hidden = linen.Dense(size, name=f"hidden_{i}", kernel_init=self.kernel_init, use_bias=self.bias)(hidden)
            if i < len(self.layer_sizes) - 1:
                hidden = self.activation(hidden)
            name = names[i + 1]
            hidden = iv.apply_at(ivs, name, hidden)
            acts[name] = hidden
        return hidden, acts


@dataclasses.dataclass(frozen=True)
class PolicyNetwork:
    """Brax `FeedForwardNetwork` interface (`init`, `apply`) plus `apply_with_activations`."""

    module: ActivationMLP
    preprocess_observations_fn: types.PreprocessObservationFn
    obs_key: str
    obs_size: int

    @property
    def layers(self) -> tuple[str, ...]:
        return layer_names(len(self.module.layer_sizes) - 1)

    def init(self, key):
        return self.module.init(key, jp.zeros((1, self.obs_size)))

    def _preprocess(self, processor_params, obs):
        if isinstance(obs, Mapping):  # same as brax.training.networks.make_policy_network
            return self.preprocess_observations_fn(
                obs[self.obs_key], brax_networks.normalizer_select(processor_params, self.obs_key)
            )
        return self.preprocess_observations_fn(obs, processor_params)

    def apply_with_activations(self, processor_params, policy_params, obs, intervention: iv.Interventions = None):
        return self.module.apply(policy_params, self._preprocess(processor_params, obs), intervention)

    def apply(self, processor_params, policy_params, obs, intervention: iv.Interventions = None):
        return self.apply_with_activations(processor_params, policy_params, obs, intervention)[0]


def make_ppo_networks(
    observation_size: types.ObservationSize,
    action_size: int,
    preprocess_observations_fn: types.PreprocessObservationFn = types.identity_observation_preprocessor,
    policy_hidden_layer_sizes: Sequence[int] = (32,) * 4,
    activation: Callable = linen.swish,
    policy_obs_key: str = "state",
    policy_network_kernel_init_fn: Callable = jax.nn.initializers.lecun_uniform,
    policy_network_kernel_init_kwargs: Mapping[str, Any] | None = None,
    distribution_type: str = "tanh_normal",
    policy_kind: str = "mlp",
    frame_size: int = 45,
    adapt_hidden_layer_sizes: Sequence[int] = (256, 128),
    **value_kwargs,
) -> ppo_networks.PPONetworks:
    """Drop-in for `brax...ppo.networks.make_ppo_networks` (same arguments and defaults).

    The value network and action distribution are Brax's own; only the policy network is ours.
    policy_kind: "mlp" (this module), "rma_teacher" / "rma_student" (`drdiag.policies.rma`; frame_size
    = one actor-obs frame, adapt_hidden_layer_sizes = the student's adaptation module).
    """
    if distribution_type != "tanh_normal":
        raise ValueError("only the tanh_normal distribution (Brax's default, docs/06 Q20) is supported")
    for key in ("noise_std_type", "init_noise_std", "state_dependent_std", "mean_clip_scale", "mean_kernel_init_fn"):
        if key in value_kwargs:
            raise ValueError(f"{key} only applies to distribution_type='normal'")
    stock = ppo_networks.make_ppo_networks(
        observation_size,
        action_size,
        preprocess_observations_fn=preprocess_observations_fn,
        policy_hidden_layer_sizes=policy_hidden_layer_sizes,
        activation=activation,
        policy_obs_key=policy_obs_key,
        policy_network_kernel_init_fn=policy_network_kernel_init_fn,
        policy_network_kernel_init_kwargs=policy_network_kernel_init_kwargs,
        distribution_type=distribution_type,
        **value_kwargs,
    )
    if policy_kind != "mlp":
        from drdiag.policies import rma  # local: rma builds on this module

        policy = rma.make_policy_network(
            policy_kind, observation_size, stock.parametric_action_distribution.param_size, preprocess_observations_fn,
            policy_hidden_layer_sizes, activation,
            policy_network_kernel_init_fn(**(policy_network_kernel_init_kwargs or {})), frame_size,
            adapt_hidden_layer_sizes)
        return stock.replace(policy_network=policy)
    module = ActivationMLP(
        layer_sizes=[*policy_hidden_layer_sizes, stock.parametric_action_distribution.param_size],
        activation=activation,
        kernel_init=policy_network_kernel_init_fn(**(policy_network_kernel_init_kwargs or {})),
    )
    obs_size = brax_networks._get_obs_state_size(observation_size, policy_obs_key)
    policy = PolicyNetwork(module, preprocess_observations_fn, policy_obs_key, obs_size)
    return stock.replace(policy_network=policy)


def forward(networks: ppo_networks.PPONetworks, params, obs, intervention: iv.Interventions = None):
    """docs/03 §2 interface: (deterministic action, activations). `params` = Brax (normalizer, policy, ...)."""
    logits, acts = networks.policy_network.apply_with_activations(params[0], params[1], obs, intervention)
    return networks.parametric_action_distribution.mode(logits), acts


def make_inference_fn(networks: ppo_networks.PPONetworks):
    """Like Brax's `make_inference_fn`, but the policy takes an intervention and returns activations.

    `make_policy(params, deterministic)` -> `policy(obs, key, intervention=None) -> (action, extras)`
    with `extras["activations"]`. Actions are bit-identical to Brax's policy for the same params and key.
    """

    def make_policy(params, deterministic: bool = False):
        dist = networks.parametric_action_distribution

        def policy(obs, key_sample, intervention: iv.Interventions = None):
            logits, acts = networks.policy_network.apply_with_activations(params[0], params[1], obs, intervention)
            if deterministic:
                return dist.mode(logits), {"activations": acts}
            raw = dist.sample_no_postprocessing(logits, key_sample)
            return dist.postprocess(raw), {"activations": acts, "raw_action": raw}

        return policy

    return make_policy
