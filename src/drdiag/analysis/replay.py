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


class Stepper:
    """The one compiled control step that fall collection and fall replay share.

    Bitwise replay is only promised when the *same compiled program* runs: two jitted rollouts of
    the same dynamics that differ elsewhere (e.g. one also computes a tracking error inside the
    loop) were seen to diverge after a few dozen steps on CPU (docs/04 §Determinism). So every pass
    over a batch — measuring, saving States, replaying — calls this one jitted step, one control
    step per call, and the per-step outputs are fixed: `done`, the body-frame linear velocity and
    the command (enough for fall and tracking metrics).

    Deterministic (mean) action only. A batch must be replayed with the batch shape it was recorded
    with.
    """

    def __init__(self, venv, base_env, policy: Callable):
        key0 = jax.random.PRNGKey(0)  # unused by the deterministic policy
        linvel = jax.vmap(base_env.get_local_linvel)

        def step(s):
            action, _ = policy(s.obs, key0)
            s = venv.step(s, action)
            return s, {"done": s.done.astype(bool), "linvel": linvel(s.data), "command": s.info["command"]}

        self.step = jax.jit(step)

    def run(self, state, num_steps: int):
        """num_steps control steps -> (final State, {name: (T, N, ...) numpy})."""
        outs = []
        for _ in range(num_steps):
            state, out = self.step(state)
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
