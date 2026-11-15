"""The M2 determinism checks (docs/05 M2, CLAUDE.md §5 INVALID row, §8).

One implementation, used by `tests/test_determinism.py` (CPU, untrained policy) and by
`scripts/m2_determinism.py` (GPU, trained policy; the canonical Colab / CHTC check):

  replay_twice           same State + keys rolled out twice -> bitwise-equal final State and trajectory
  noop_intervention      patching each layer with its own recorded activation, every step -> bitwise
                         equal to the unpatched rollout
  intervention_effect    sanity: a real patch (zeroing a hidden layer) does change the trajectory
  save_load              State saved at step k (state_io) + params saved (brax) -> load both, continue
                         -> bitwise equal to the uninterrupted rollout
  fall_replay            every env that fell after step k falls again at the same step in the replay
"""

import tempfile
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from brax.io import model as brax_model

from drdiag import provenance
from drdiag.analysis import replay
from drdiag.envs import state_io
from drdiag.policies import interventions as iv
from drdiag.policies import mlp_history


def run_checks(
    env,
    networks,
    params,
    state0,
    num_steps: int,
    save_step: int,
    deterministic: bool = True,
    act_seed: int = 7,
    work_dir: str | Path | None = None,
) -> dict:
    """`env`: batched, no auto-reset (e.g. FrictionVmapWrapper). `params`: Brax (normalizer, policy, value)."""
    if not 0 < save_step < num_steps:
        raise ValueError("need 0 < save_step < num_steps")
    layers = networks.policy_network.layers
    hidden = [n for n in layers if n.startswith("h")]
    make_policy = mlp_history.make_inference_fn(networks)
    policy = make_policy(params, deterministic=deterministic)
    act_key = jax.random.PRNGKey(act_seed)

    full = replay.make_rollout(env, policy, num_steps, record_layers=layers)
    final_a, traj_a = full(state0, act_key)
    report: dict = {
        "device_kind": provenance.device_kind(),
        "num_envs": int(np.asarray(traj_a["done"]).shape[1]),
        "num_steps": num_steps,
        "save_step": save_step,
        "deterministic_action": deterministic,
    }
    plain = lambda traj: {"done": traj["done"], "action": traj["action"]}  # noqa: E731

    # 1. replay twice
    final_b, traj_b = full(state0, act_key)
    ok_s, bad_s = replay.bitwise_equal(final_a, final_b)
    ok_t, bad_t = replay.bitwise_equal(traj_a, traj_b)
    report["replay_twice"] = {"ok": ok_s and ok_t, "mismatched_state_leaves": bad_s, "mismatched_traj_leaves": bad_t}

    # 2. no-op intervention at every layer
    noop = {}
    for name in layers:
        patch = iv.replace(name, traj_a[f"act/{name}"], per_step=True)
        final_p, traj_p = full(state0, act_key, 0, patch)
        ok_s, bad_s = replay.bitwise_equal(final_a, final_p)
        ok_t, bad_t = replay.bitwise_equal(plain(traj_a), plain(traj_p))
        noop[name] = {"ok": ok_s and ok_t, "mismatched_state_leaves": bad_s, "mismatched_traj_leaves": bad_t}
    report["noop_intervention"] = {"ok": all(v["ok"] for v in noop.values()), "layers": noop}

    # 3. a real intervention changes the outcome (guards against interventions being ignored)
    zero = iv.replace(hidden[0], jp.zeros_like(traj_a[f"act/{hidden[0]}"][0]))
    final_z, _ = full(state0, act_key, 0, zero)
    report["intervention_effect"] = {"ok": not replay.bitwise_equal(final_a, final_z)[0], "layer": hidden[0]}

    # 4. save at step k, load (State + params) and continue
    state_k, _ = replay.make_rollout(env, policy, save_step)(state0, act_key)
    with tempfile.TemporaryDirectory(dir=work_dir) as tmp:
        state_io.save_state(Path(tmp) / "state.pkl", state_k, extras={"act_key": act_key, "t0": save_step})
        brax_model.save_params(str(Path(tmp) / "params.pkl"), params)
        restored, extras, meta = state_io.load_state(Path(tmp) / "state.pkl")
        state_io.check_replayable(meta)
        params_r = brax_model.load_params(str(Path(tmp) / "params.pkl"))
    policy_r = make_policy(params_r, deterministic=deterministic)
    rest = replay.make_rollout(env, policy_r, num_steps - save_step)
    final_r, traj_r = rest(restored, extras["act_key"], int(extras["t0"]))
    ok_s, bad_s = replay.bitwise_equal(final_a, final_r)
    tail = jax.tree_util.tree_map(lambda x: x[save_step:], plain(traj_a))
    ok_t, bad_t = replay.bitwise_equal(tail, plain(traj_r))
    report["save_load"] = {"ok": ok_s and ok_t, "mismatched_state_leaves": bad_s, "mismatched_traj_leaves": bad_t}

    # 5. falls after the save step happen again at the same step
    orig = replay.first_done(traj_a["done"])
    rep = replay.first_done(traj_r["done"])
    after = orig >= save_step
    same = rep[after] + save_step == orig[after]
    report["fall_replay"] = {
        "ok": bool(after.any() and same.all()),
        "falls_before_save_step": int(((orig >= 0) & ~after).sum()),
        "falls_after_save_step": int(after.sum()),
        "reproduced_at_same_step": int(same.sum()),
    }

    report["all_ok"] = all(report[k]["ok"] for k in CHECKS)
    return report


CHECKS = ("replay_twice", "noop_intervention", "intervention_effect", "save_load", "fall_replay")
