"""Closed-loop rollouts for evaluation and fall replay (docs/03 §6).

`make_rollout` steps a batched env (e.g. `FrictionVmapWrapper` — no auto-reset, so a fall stays a
fall) under a policy from `drdiag.policies.mlp_history.make_inference_fn`, optionally with an
intervention applied at every step. Everything that decides the trajectory is an input:
the State (MJX data, obs history, env PRNG keys, μ) and the action key. The action key for global
control step t is `fold_in(act_key, t)`, so a replay that starts from a State saved at step k
passes `t0=k` and draws the same action noise the original rollout drew from step k on.
Diagnosis uses the deterministic (mean) action (CLAUDE.md §7), where the key is unused.

Per-step interventions (`per_step=True`) are indexed by the step *within this rollout* (0..T-1).
"""

from typing import Callable, Sequence

import jax
import jax.numpy as jp
import numpy as np

from drdiag.policies import interventions as iv


def make_rollout(env, policy: Callable, num_steps: int, record_layers: Sequence[str] = ()):
    """Returns jitted `rollout(state, act_key, t0=0, intervention=None) -> (final_state, traj)`.

    traj["done"], traj["action"]: (T, N, ...) for the steps 1..T after `state`;
    traj["act/<layer>"]: activations the policy computed at each step for each layer in `record_layers`
    (after any intervention on that layer).
    """
    record_layers = tuple(record_layers)

    @jax.jit
    def rollout(state, act_key, t0=0, intervention: iv.Interventions = None):
        ivs = iv.as_tuple(intervention)

        def body(carry, t):
            s = carry
            step_ivs = tuple(i.at(t) for i in ivs)
            action, extras = policy(s.obs, jax.random.fold_in(act_key, t0 + t), step_ivs or None)
            s = env.step(s, action)
            out = {"done": s.done, "action": action}
            for name in record_layers:
                out[f"act/{name}"] = extras["activations"][name]
            return s, out

        return jax.lax.scan(body, state, jp.arange(num_steps))

    return rollout


# Bump when the Stepper program changes; fall States record it and diagnosis refuses a mismatch.
STEPPER_VERSION = "slots-v1"


def _slot(h, a):
    """One patch slot (docs/03 §6). Per env: optionally move h along unit u until the probe w·h + b
    reads `target`, by (target − reading)/‖w‖ (Variant A when u = w/‖w‖, a matched-size random
    control otherwise, Variant B with a donor's reading as target); optionally replace h by `donor`
    (whole-layer patch). Both off -> h unchanged (jp.where, bitwise)."""
    reading = h @ a["w"] + a["b"]
    shifted = h + ((a["target"] - reading) / a["w_norm"])[..., None] * a["u"]
    h = jp.where(a["shift"][..., None], shifted, h)
    return jp.where(a["replace"][..., None], a["donor"], h)


def off_slot(n: int, d: int) -> dict:
    """Slot args that leave a (n, d) layer unchanged."""
    return {
        "w": jp.zeros((d,), jp.float32), "b": jp.float32(0.0), "w_norm": jp.float32(1.0),
        "target": jp.zeros((n,), jp.float32), "u": jp.zeros((n, d), jp.float32),
        "shift": jp.zeros((n,), bool), "donor": jp.zeros((n, d), jp.float32), "replace": jp.zeros((n,), bool),
    }


def set_reading(patch: dict, layer: str, w, b, target, mask, u=None, scale=None) -> dict:
    """Patch with `layer`'s slot set to move along u (default the probe direction w/‖w‖) until the
    probe (w, b; raw activation units) reads `target` (N,), in envs where `mask` (N,) is True.

    scale: the step per unit of (target − reading); default 1/‖w‖ (with u = w/‖w‖ the probe then
    reads `target`). The mean-difference direction β passes u = β/‖β‖ and scale = ‖β‖, i.e. a shift
    of (target − reading)·β. Slot data only (stored as w_norm = 1/scale): the program is unchanged."""
    slot = patch[layer]
    n, d = slot["u"].shape
    w = jp.asarray(w, jp.float32)
    if u is None:
        u = jp.broadcast_to(w / jp.linalg.norm(w), (n, d))
    w_norm = jp.linalg.norm(w) if scale is None else jp.float32(1.0 / float(scale))
    new = dict(slot, w=w, b=jp.float32(b), w_norm=w_norm,
               target=jp.broadcast_to(jp.asarray(target, jp.float32), (n,)),
               u=jp.broadcast_to(jp.asarray(u, jp.float32), (n, d)), shift=jp.asarray(mask, bool))
    return {**patch, layer: new}


def replace_layer(patch: dict, layer: str, donor, mask) -> dict:
    """Patch with `layer` replaced by `donor` (N, d) in envs where `mask` is True."""
    slot = patch[layer]
    return {**patch, layer: dict(slot, donor=jp.asarray(donor, jp.float32), replace=jp.asarray(mask, bool))}


class Stepper:
    """The one compiled control step that fall collection and every fall replay share.

    Bitwise replay is only promised when the *same compiled program* runs: two jitted rollouts of
    the same dynamics that differ elsewhere (e.g. one also computes a tracking error inside the
    loop) were seen to diverge after a few dozen steps on CPU (docs/04 §Determinism, 06 Q25). So
    every pass over a batch — measuring, saving States, unpatched and patched replays — calls this
    one jitted step, one control step per call, with a patch slot (`_slot`) on every patchable
    layer. Collection passes all slots off; a diagnosis replay passes slot data, never a different
    program. Outputs are fixed: `done`, body-frame linear velocity, command, and every layer's
    activation (after its patch; left on the device — `run` drops them).

    Deterministic (mean) action only. A batch must be replayed with the batch shape it was recorded
    with. Changing this class (or the policy network) changes the program: falls collected before
    the change must be re-collected (the unpatched replay check catches it).
    """

    def __init__(self, venv, base_env, policy: Callable, patch_layers: Sequence[str] | None = None):
        """patch_layers: default every policy layer except the output ("logits")."""
        key0 = jax.random.PRNGKey(0)  # unused by the deterministic policy
        linvel = jax.vmap(base_env.get_local_linvel)
        self._patch_layers = tuple(patch_layers) if patch_layers is not None else None
        self._policy, self._key0 = policy, key0
        self._off: dict[int, dict] = {}
        self._dims: dict[str, int] | None = None

        def step(s, patch):
            ivs = tuple(iv.Intervention(layer=l, fn=_slot, args=patch[l]) for l in sorted(patch))
            action, extras = policy(s.obs, key0, ivs)
            s = venv.step(s, action)
            out = {"done": s.done.astype(bool), "linvel": linvel(s.data), "command": s.info["command"],
                   "acts": extras["activations"]}
            return s, out

        self._step = jax.jit(step)

    def layer_dims(self, state) -> dict[str, int]:
        """Width of every policy layer (from the policy's output shapes; no compute)."""
        if self._dims is None:
            _, extras = jax.eval_shape(lambda o: self._policy(o, self._key0), state.obs)
            self._dims = {k: int(v.shape[-1]) for k, v in extras["activations"].items()}
        return self._dims

    def patch_layers(self, state) -> tuple[str, ...]:
        if self._patch_layers is None:
            self._patch_layers = tuple(l for l in self.layer_dims(state) if l != "logits")
        return self._patch_layers

    def off(self, state) -> dict:
        """All-off patch for this batch (one slot per patchable layer)."""
        n = int(state.done.shape[0])
        if n not in self._off:
            dims = self.layer_dims(state)
            self._off[n] = {l: off_slot(n, dims[l]) for l in self.patch_layers(state)}
        return self._off[n]

    def step(self, state, patch: dict | None = None):
        """One control step -> (State, outputs on the device)."""
        return self._step(state, self.off(state) if patch is None else patch)

    def run(self, state, num_steps: int, patch: dict | None = None):
        """num_steps control steps -> (final State, {done, linvel, command: (T, N, ...) numpy})."""
        outs = []
        for _ in range(num_steps):
            state, out = self.step(state, patch)
            out.pop("acts")
            outs.append(out)
        stacked = jax.tree_util.tree_map(lambda *xs: np.asarray(jp.stack(xs)), *outs) if outs else {}
        return state, stacked


def first_done(done) -> np.ndarray:
    """(T, N) done flags -> (N,) index of the first done step, or -1 if the env never fell."""
    done = np.asarray(done).astype(bool)
    return np.where(done.any(axis=0), done.argmax(axis=0), -1)


def bitwise_equal(a, b) -> tuple[bool, int]:
    """(all leaves bitwise equal, number of mismatched leaves)."""
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    if len(la) != len(lb):
        return False, abs(len(la) - len(lb))
    bad = sum(np.asarray(x).tobytes() != np.asarray(y).tobytes() for x, y in zip(la, lb))
    return bad == 0, int(bad)
