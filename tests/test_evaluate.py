"""Evaluation sweep + fall collection (drdiag.analysis.evaluate), CPU, untrained policy (falls quickly)."""

import json

import jax
import jax.numpy as jp
import numpy as np
import pandas as pd
import pytest
from brax.training.acme import running_statistics, specs

from drdiag.analysis import evaluate, record, replay
from drdiag.envs import go1, state_io
from drdiag.policies import mlp_history
from drdiag.train import stock

RUN_CFG = {
    "run_name": "test_eval",
    "env_name": "Go1JoystickFlatTerrain",
    "env_overrides": {"impl": "jax"},
    "obs": {"strip_linvel": True, "history_len": 3},
    "fall": {"rule": "height_tilt", "min_trunk_height": 0.15, "max_tilt_deg": 60},
    "domain_randomization": {
        "type": "friction_regions", "train_range": [0.2, 0.8], "hole": [0.32, 0.4], "rare_band": [0.2, 0.25], "rho_rare": 0.05,
    },
    "seed": 3,
}
VALUES = [0.05, 0.36, 0.8]  # beyond, hole, top of the training range (float32 0.8 > 0.8)
EPS, SECONDS, DELTAS = 3, 2.0, [0.1, 0.4]


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    env_cfg, ppo_cfg = stock.resolve_configs(RUN_CFG)
    env = go1.make_env(RUN_CFG["env_name"], env_cfg, RUN_CFG)
    networks = mlp_history.make_ppo_networks(
        env.observation_size, env.action_size, preprocess_observations_fn=running_statistics.normalize,
        policy_hidden_layer_sizes=(32, 32), value_hidden_layer_sizes=(16,), value_obs_key="privileged_state",
    )
    spec = jax.tree_util.tree_map(
        lambda s: specs.Array(s, jp.float32), env.observation_size, is_leaf=lambda x: isinstance(x, tuple)
    )
    key = jax.random.PRNGKey(0)
    params = (running_statistics.init_state(spec), networks.policy_network.init(key), networks.value_network.init(key))
    out = tmp_path_factory.mktemp("eval")
    record = {"run_cfg": RUN_CFG}
    episodes, falls = evaluate.evaluate(
        env, networks, params, record, out, VALUES, EPS, SECONDS, DELTAS, batch_size=4,  # 9 episodes -> 3 batches
    )
    return env, networks, params, out, episodes, falls


@pytest.mark.slow
def test_tables(result):
    _, _, _, out, episodes, falls = result
    assert len(episodes) == len(VALUES) * EPS
    assert sorted(episodes["episode"]) == list(range(len(VALUES) * EPS))
    assert dict(zip(episodes["value"].round(3), episodes["region"])) == {0.05: "beyond", 0.36: "hole", 0.8: "common"}
    assert episodes["run_id"].eq("test_eval_s3").all()
    assert episodes["fell"].sum() >= 3, "untrained policy should fall"
    assert len(falls) == episodes["fell"].sum() * len(DELTAS)
    assert pd.read_parquet(out / "episodes.parquet").equals(episodes)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["invalid_replays"] == 0 and summary["fall_states"] == falls["has_state"].sum()


@pytest.mark.slow
def test_every_saved_fall_replays_to_the_same_step(result):
    *_, falls = result
    with_state = falls[falls["has_state"]]
    assert len(with_state) > 0
    assert with_state["replay_reproduced"].all()
    # States are saved Δ before the fall (or not at all if the robot fell sooner than Δ).
    dt = 0.02
    fall_idx = (with_state["fall_time_s"] / dt).round().astype(int) - 1
    assert ((fall_idx - with_state["save_index"]) == (with_state["delta_s"] / dt).round().astype(int)).all()


@pytest.mark.slow
def test_saved_state_is_the_state_at_its_save_index(result):
    env, networks, params, out, episodes, falls = result
    row = falls[falls["has_state"] & (falls["save_index"] >= 0)].iloc[0]
    state, extras, meta = state_io.load_state(out / row["state_file"])
    assert meta["delta_s"] == row["delta_s"] and int(extras["save_index"][row["env_index"]]) == row["save_index"]

    # Re-create the batch from scratch and step it to the save index with the same Stepper program.
    penv = record.property_eval(RUN_CFG, env)
    policy = mlp_history.make_inference_fn(networks)(params, deterministic=True)
    batch_eps = episodes[episodes["batch"] == row["batch"]].sort_values("env_index")
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(0), i))(jp.asarray(batch_eps["episode"].to_numpy()))
    s0 = jax.jit(penv.venv.reset_at)(keys, jp.asarray(batch_eps["value"].to_numpy(), jp.float32))
    s, _ = replay.Stepper(penv.venv, env.unwrapped, policy).run(s0, int(row["save_index"]) + 1)
    i = int(row["env_index"])
    pick = lambda tree: jax.tree_util.tree_map(lambda x: np.asarray(x)[i], tree)  # noqa: E731
    assert replay.bitwise_equal(pick(state), pick(s))[0]


def test_latest_checkpoint(tmp_path):
    assert stock.latest_checkpoint(tmp_path) is None
    for d in ("checkpoints/seg_000000000000/000000100", "checkpoints/seg_000000000000/000000200",
              "checkpoints/seg_000000000150/000000100", "checkpoints/000000050"):
        (tmp_path / d).mkdir(parents=True)
    path, step = stock.latest_checkpoint(tmp_path)
    assert step == 250 and path.name == "000000100" and path.parent.name == "seg_000000000150"


def test_check_resume_cfg():
    base = {"seed": 0, "obs": {"history_len": 15}, "ppo_overrides": {"discounting": 0.97, "num_timesteps": 100, "num_evals": 3}}
    assert stock.check_resume_cfg(base, base) is None
    longer = {**base, "ppo_overrides": {**base["ppo_overrides"], "num_timesteps": 300, "num_evals": 7}}
    assert stock.check_resume_cfg(base, longer) == 100
    assert stock.check_resume_cfg(base, {**longer, "purpose": "edited note"}) == 100
    assert stock.check_resume_cfg(base, {**base, "purpose": "edited note"}) is None
    assert stock.check_resume_cfg(longer, base) == 300  # shorter: trains to it, or exports a checkpoint past it
    for bad in (
        {**longer, "seed": 1},
        {**longer, "ppo_overrides": {**longer["ppo_overrides"], "discounting": 0.99}},
    ):
        with pytest.raises(ValueError):
            stock.check_resume_cfg(base, bad)
