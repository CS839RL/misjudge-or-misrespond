"""RMA-style policies for one hidden property (Kumar et al., RSS 2021), as used by the diagnosis.

Teacher ("rma_teacher"): an MLP on [newest actor-obs frame, true property value] — the env's
obs["mu"] (`drdiag.envs.go1.PrivilegedObsWrapper`). Trained with Brax PPO like every other policy.
With a single scalar property the RMA "extrinsics" z is just the (raw) value itself, so there is no
encoder.

Student ("rma_student"): an adaptation module reads the normalized actor history obs["state"] and
outputs ẑ, an estimate of the value in raw units; the teacher's MLP then acts on [newest frame, ẑ].
The student never reads obs["mu"]. Its estimate is an explicit layer, "z", so:
  * setting z to the true value (an intervention on "z" with w = 1, b = 0) makes the student act
    exactly like the teacher — RMA's ẑ → z swap, the ground-truth misjudgment test (docs/01 §4),
    which here is also the privileged-teacher recoverability check;
  * probes, patching and the per-fall diagnosis run on it unchanged (same policy interface as
    `drdiag.policies.mlp_history`: `apply_with_activations`, `layers`, `init`).

Layers
  teacher: "input" ([frame, value], normalized), "h0".."hK", "logits"            (as MLP-H)
  student: "a0".."aJ" (adaptation hidden), "z" (estimate, raw units), then the teacher's layers,
           where the teacher's "input" holds [frame, normalized ẑ]

Student params = {"params": {"adapt": <adaptation module>, "policy": <teacher params["params"]>}}.
The normalizer is the teacher's (it has statistics for obs["state"] and obs["mu"]); ẑ is normalized
with the "mu" statistics before the teacher's MLP reads it.
"""

import dataclasses
from typing import Callable, Sequence

import jax
import jax.numpy as jp
from brax.training import networks as brax_networks
from brax.training import types
from flax import linen

from drdiag.envs.go1 import PRIV_KEY
from drdiag.policies import interventions as iv
from drdiag.policies.mlp_history import ActivationMLP, layer_names

ESTIMATE_LAYER = "z"


def adapt_layer_names(num_hidden: int) -> tuple[str, ...]:
    return (*(f"a{i}" for i in range(num_hidden)), ESTIMATE_LAYER)


class AdaptationModule(linen.Module):
    """History (normalized) -> ẑ (raw property units). Exposes "a0".."aJ" and "z"."""

    hidden_sizes: Sequence[int]
    activation: Callable = linen.swish

    @linen.compact
    def __call__(self, x: jp.ndarray, intervention: iv.Interventions = None) -> tuple[jp.ndarray, dict]:
        ivs = iv.as_tuple(intervention)
        names = adapt_layer_names(len(self.hidden_sizes))
        acts = {}
        h = x
        for i, size in enumerate(self.hidden_sizes):
            h = self.activation(linen.Dense(size, name=f"hidden_{i}")(h))
            h = iv.apply_at(ivs, names[i], h)
            acts[names[i]] = h
        z = linen.Dense(1, name="out")(h)
        z = iv.apply_at(ivs, ESTIMATE_LAYER, z)
        acts[ESTIMATE_LAYER] = z
        return z, acts


class StudentModule(linen.Module):
    layer_sizes: Sequence[int]  # teacher MLP: hidden sizes + output size
    adapt_sizes: Sequence[int]
    frame_size: int
    activation: Callable = linen.swish
    kernel_init: Callable = jax.nn.initializers.lecun_uniform()

    @property
    def layers(self) -> tuple[str, ...]:
        return (*adapt_layer_names(len(self.adapt_sizes)), *layer_names(len(self.layer_sizes) - 1))

    @linen.compact
    def __call__(self, hist, mu_mean, mu_std, intervention: iv.Interventions = None):
        ivs = iv.as_tuple(intervention)
        iv.check_layers(ivs, self.layers)
        a_names = set(adapt_layer_names(len(self.adapt_sizes)))
        z, acts = AdaptationModule(self.adapt_sizes, self.activation, name="adapt")(
            hist, tuple(i for i in ivs if i.layer in a_names))
        x = jp.concatenate([hist[..., -self.frame_size:], (z - mu_mean) / mu_std], axis=-1)
        logits, t_acts = ActivationMLP(self.layer_sizes, self.activation, self.kernel_init, name="policy")(
            x, tuple(i for i in ivs if i.layer not in a_names))
        return logits, {**acts, **t_acts}


def _norm(preprocess, processor_params, obs, key):
    return preprocess(obs[key], brax_networks.normalizer_select(processor_params, key))


@dataclasses.dataclass(frozen=True)
class TeacherNetwork:
    """Brax policy-network interface for the teacher (reads obs["state"]'s newest frame + obs["mu"])."""

    module: ActivationMLP
    preprocess_observations_fn: types.PreprocessObservationFn
    frame_size: int
    obs_size: int
    obs_key: str = "state"

    @property
    def layers(self) -> tuple[str, ...]:
        return layer_names(len(self.module.layer_sizes) - 1)

    def init(self, key):
        return self.module.init(key, jp.zeros((1, self.frame_size + 1)))

    def apply_with_activations(self, processor_params, policy_params, obs, intervention: iv.Interventions = None):
        s = _norm(self.preprocess_observations_fn, processor_params, obs, self.obs_key)
        m = _norm(self.preprocess_observations_fn, processor_params, obs, PRIV_KEY)
        return self.module.apply(policy_params, jp.concatenate([s[..., -self.frame_size:], m], axis=-1), intervention)

    def apply(self, processor_params, policy_params, obs, intervention: iv.Interventions = None):
        return self.apply_with_activations(processor_params, policy_params, obs, intervention)[0]


@dataclasses.dataclass(frozen=True)
class StudentNetwork:
    """Brax policy-network interface for the student (reads obs["state"] only)."""

    module: StudentModule
    preprocess_observations_fn: types.PreprocessObservationFn
    obs_size: int
    obs_key: str = "state"
    estimate_layer: str = ESTIMATE_LAYER

    @property
    def layers(self) -> tuple[str, ...]:
        return self.module.layers

    def init(self, key):
        return self.module.init(key, jp.zeros((1, self.obs_size)), jp.zeros((1,)), jp.ones((1,)))

    def apply_with_activations(self, processor_params, policy_params, obs, intervention: iv.Interventions = None):
        hist = _norm(self.preprocess_observations_fn, processor_params, obs, self.obs_key)
        mu = brax_networks.normalizer_select(processor_params, PRIV_KEY)
        return self.module.apply(policy_params, hist, mu.mean, mu.std, intervention)

    def apply(self, processor_params, policy_params, obs, intervention: iv.Interventions = None):
        return self.apply_with_activations(processor_params, policy_params, obs, intervention)[0]


def make_policy_network(kind: str, observation_size, param_size: int, preprocess_observations_fn,
                        policy_hidden_layer_sizes: Sequence[int], activation: Callable, kernel_init: Callable,
                        frame_size: int, adapt_hidden_layer_sizes: Sequence[int] = (256, 128)):
    if not isinstance(observation_size, dict) or PRIV_KEY not in observation_size:
        raise ValueError(f"RMA policies need the privileged obs[{PRIV_KEY!r}] (run config obs.privileged = true)")
    obs_size = brax_networks._get_obs_state_size(observation_size, "state")  # pylint: disable=protected-access
    if obs_size % frame_size:
        raise ValueError(f"obs['state'] size {obs_size} is not a multiple of frame_size {frame_size}")
    layer_sizes = [*policy_hidden_layer_sizes, param_size]
    if kind == "rma_teacher":
        return TeacherNetwork(ActivationMLP(layer_sizes, activation, kernel_init), preprocess_observations_fn,
                              frame_size, obs_size)
    if kind == "rma_student":
        module = StudentModule(layer_sizes, tuple(adapt_hidden_layer_sizes), frame_size, activation, kernel_init)
        return StudentNetwork(module, preprocess_observations_fn, obs_size)
    raise ValueError(f"unknown RMA policy kind {kind!r}")


def student_params(teacher_policy_params, adapt_params) -> dict:
    """Student policy params from the teacher's policy params and the adaptation module's params."""
    return {"params": {"adapt": adapt_params["params"], "policy": teacher_policy_params["params"]}}
