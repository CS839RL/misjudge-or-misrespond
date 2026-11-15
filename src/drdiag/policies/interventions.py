"""Interventions on a policy's hidden activations (docs/03 §2, §5, §6).

An `Intervention` names a layer and a function h -> h' applied to that layer's activation inside
the forward pass, before the next layer reads it. It is a pytree: `layer` and `fn` are static
(part of the jit cache key), `args` holds the arrays the function needs (probe weights, targets,
donor activations), so a jitted rollout can be re-run with new args without recompiling.

`args` may carry a leading time axis (`per_step=True`); a rollout then hands the function
`args[t]` at control step t (`drdiag.analysis.replay`). Patching once is not patching (CLAUDE.md
§8): every intervention here is applied at every step it is passed to.

Shapes: h is (..., d) — batched over envs during rollouts. Per-env args broadcast the same way.
Probe weights `w`, `b` must be in **raw activation units** (docs/03 §6 step 3).
"""

from typing import Any, Callable, Sequence

import jax
import jax.numpy as jp
from flax import struct


@struct.dataclass
class Intervention:
    layer: str = struct.field(pytree_node=False)
    fn: Callable[[jp.ndarray, Any], jp.ndarray] = struct.field(pytree_node=False)
    args: Any = None
    per_step: bool = struct.field(pytree_node=False, default=False)

    def at(self, t) -> "Intervention":
        """The intervention as applied at step t (slices `args` when `per_step`)."""
        if not self.per_step:
            return self
        return self.replace(args=jax.tree_util.tree_map(lambda a: a[t], self.args), per_step=False)


Interventions = Intervention | Sequence[Intervention] | None


def as_tuple(intervention: Interventions) -> tuple[Intervention, ...]:
    if intervention is None:
        return ()
    if isinstance(intervention, Intervention):
        return (intervention,)
    return tuple(intervention)


def check_layers(interventions: tuple[Intervention, ...], layers: Sequence[str]) -> None:
    """A misspelled layer name would silently patch nothing; refuse it."""
    for iv in interventions:
        if iv.layer not in layers:
            raise ValueError(f"intervention on unknown layer {iv.layer!r}; layers are {tuple(layers)}")
        if iv.per_step:
            raise ValueError("per-step intervention passed to the network; slice it with .at(t) first")


def apply_at(interventions: tuple[Intervention, ...], layer: str, h: jp.ndarray) -> jp.ndarray:
    for iv in interventions:
        if iv.layer == layer:
            h = iv.fn(h, iv.args)
    return h


# --- constructors -------------------------------------------------------------------------------


def _replace(h, value):
    if value.shape != h.shape:
        raise ValueError(f"replacement shape {value.shape} != activation shape {h.shape}")
    return value.astype(h.dtype)


def replace(layer: str, value, per_step: bool = False) -> Intervention:
    """h' = value. Whole-layer patch (docs/03 §5 ablation, §6 step 6); with h's own recorded
    value it is the no-op test (CLAUDE.md §8)."""
    return Intervention(layer=layer, fn=_replace, args=jp.asarray(value), per_step=per_step)


def _set_along(h, args):
    w, b, target = args["w"], args["b"], args["target"]
    reading = h @ w + b
    return h + ((target - reading) / (w @ w))[..., None] * w


def set_along(layer: str, w, b, target, per_step: bool = False) -> Intervention:
    """Variant A (docs/03 §6 step 3): move h along w until the linear probe w·h + b reads `target`.
    h' = h + ((target − w·h − b) / ‖w‖²) w. Leaves the part of h orthogonal to w unchanged."""
    args = {"w": jp.asarray(w), "b": jp.asarray(b), "target": jp.asarray(target)}
    return Intervention(layer=layer, fn=_set_along, args=args, per_step=per_step)


def _swap_component(h, args):
    u, donor = args["u"], args["donor"]
    return h + ((donor - h) @ u)[..., None] * u


def swap_component(layer: str, u, donor, per_step: bool = False) -> Intervention:
    """Targeted patch (docs/03 §5) and Variant B: replace h's component along unit vector u with
    the donor activation's. h' = h + (u·h_donor − u·h) u. `u` must have unit norm."""
    return Intervention(
        layer=layer, fn=_swap_component, args={"u": jp.asarray(u), "donor": jp.asarray(donor)}, per_step=per_step
    )
