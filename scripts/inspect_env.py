"""M0: inspect the installed Go1 joystick env and record the facts the project relies on.

Resolves the VERIFY items in docs/03 and docs/04 against the *installed* Playground, not
GitHub. Prints a report and writes it to results/m0_env_inspection.json.

    uv run python scripts/inspect_env.py            # CPU is fine (Mac)
"""

import inspect
import json
import os
import platform
import sys
from importlib import metadata

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params

ENV_NAME = "Go1JoystickFlatTerrain"
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "m0_env_inspection.json")


def _versions() -> dict:
    pkgs = ["playground", "jax", "jaxlib", "mujoco", "mujoco-mjx", "brax", "flax", "warp-lang"]
    out = {p: metadata.version(p) for p in pkgs}
    out["python"] = sys.version.split()[0]
    out["platform"] = platform.platform()
    out["jax_devices"] = [str(d) for d in jax.devices()]
    return out


def _geom_facts(m: mujoco.MjModel, gid: int) -> dict:
    return {
        "name": m.geom(gid).name,
        "body": m.body(m.geom_bodyid[gid]).name,
        "friction": m.geom_friction[gid].tolist(),
        "priority": int(m.geom_priority[gid]),
        "condim": int(m.geom_condim[gid]),
        "contype": int(m.geom_contype[gid]),
        "conaffinity": int(m.geom_conaffinity[gid]),
    }


def _can_collide(m: mujoco.MjModel, g1: int, g2: int) -> bool:
    return bool(
        (m.geom_contype[g1] & m.geom_conaffinity[g2])
        or (m.geom_contype[g2] & m.geom_conaffinity[g1])
    )


def _model_facts(env) -> dict:
    m = env.mj_model
    floor = m.geom("floor").id
    trunk = m.body("trunk").id
    floor_colliders = [
        m.geom(g).name or f"geom{g}" for g in range(m.ngeom) if g != floor and _can_collide(m, g, floor)
    ]
    trunk_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == trunk]
    actuators = []
    for a in range(m.nu):
        actuators.append({
            "name": m.actuator(a).name,
            "gaintype": int(m.actuator_gaintype[a]),
            "biastype": int(m.actuator_biastype[a]),
            "gainprm0": float(m.actuator_gainprm[a, 0]),
            "biasprm012": m.actuator_biasprm[a, :3].tolist(),
            "forcerange": m.actuator_forcerange[a].tolist(),
            "forcelimited": int(m.actuator_forcelimited[a]),
        })
    return {
        "xml_path": str(env.xml_path),
        "opt_timestep": float(m.opt.timestep),
        "floor": _geom_facts(m, floor),
        "geoms_that_can_touch_floor": floor_colliders,
        "trunk_geoms": [_geom_facts(m, g) for g in trunk_geoms],
        "trunk_can_touch_floor": any(_can_collide(m, g, floor) for g in trunk_geoms),
        "actuators": actuators,
        "dof_damping_joints": m.dof_damping[6:].tolist(),
        "dof_frictionloss_joints": m.dof_frictionloss[6:].tolist(),
        "dof_armature_joints": m.dof_armature[6:].tolist(),
        "torso_subtree_mass": float(m.body_subtreemass[trunk]),
    }


def _obs_facts(env) -> dict:
    """Reset with noise off and identify the actor-obs layout empirically."""
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    obs = state.obs
    s = np.asarray(obs["state"])
    local_linvel = np.asarray(env.get_local_linvel(state.data))
    gyro = np.asarray(env.get_gyro(state.data))
    cmd = np.asarray(state.info["command"])
    # Two steps with different actions: which action shows up in the last-action slice?
    step = jax.jit(env.step)
    state1 = step(state, jp.full(env.action_size, 0.1))
    state2 = step(state1, jp.full(env.action_size, 0.2))
    s1, s2 = np.asarray(state1.obs["state"]), np.asarray(state2.obs["state"])
    return {
        "obs_keys": {k: list(np.shape(v)) for k, v in obs.items()},
        "state_0_3_equals_local_linvel": bool(np.allclose(s[0:3], local_linvel, atol=1e-6)),
        "state_3_6_equals_gyro": bool(np.allclose(s[3:6], gyro, atol=1e-6)),
        "state_last3_equals_command": bool(np.allclose(s[-3:], cmd, atol=1e-6)),
        # obs layout: linvel 0:3, gyro 3:6, gravity 6:9, qpos 9:21, qvel 21:33, last_act 33:45, cmd 45:48
        "last_act_slice_after_step1": float(s1[33:45].mean()),  # 0.1 if obs holds a_t, 0.0 if a_{t-1}
        "last_act_slice_after_step2": float(s2[33:45].mean()),  # 0.2 if obs holds a_t, 0.1 if a_{t-1}
        "info_keys": sorted(state.info.keys()),
    }


def _termination_facts(env) -> dict:
    """Which body states end the episode under the stock termination?"""
    state = jax.jit(env.reset)(jax.random.PRNGKey(1))
    term = jax.jit(env._get_termination)  # pylint: disable=protected-access
    fwd = jax.jit(lambda d: __import__("mujoco.mjx", fromlist=["mjx"]).forward(env.mjx_model, d))

    def done_with(qpos):
        d = fwd(state.data.replace(qpos=qpos, qvel=jp.zeros_like(state.data.qvel)))
        return bool(term(d))

    q = state.data.qpos
    upside_down = q.at[3:7].set(jp.array([0.0, 1.0, 0.0, 0.0]))  # 180 deg about x
    tilted_80 = q.at[3:7].set(jp.array([np.cos(np.deg2rad(40)), np.sin(np.deg2rad(40)), 0.0, 0.0]))
    trunk_on_floor = q.at[2].set(0.02)  # trunk centre 2 cm above floor, upright
    return {
        "nominal_upright": done_with(q),
        "upside_down": done_with(upside_down),
        "tilted_80deg_roll": done_with(tilted_80),
        "trunk_at_2cm_upright": done_with(trunk_on_floor),
        "source": inspect.getsource(env._get_termination).strip(),  # pylint: disable=protected-access
    }


def _dr_facts(env) -> dict:
    randomizer = registry.get_domain_randomizer(ENV_NAME)
    keys = jax.random.split(jax.random.PRNGKey(2), 512)
    model_v, _ = randomizer(env.mjx_model, keys)
    base = env.mjx_model
    randomized = []
    for name in sorted(vars(model_v)):
        v, b = getattr(model_v, name), getattr(base, name, None)
        if hasattr(v, "shape") and hasattr(b, "shape") and v.shape == (512, *b.shape):
            if not np.allclose(np.asarray(v), np.asarray(b)[None]):
                randomized.append(name)
    floor = env.mj_model.geom("floor").id
    mu = np.asarray(model_v.geom_friction[:, floor, 0])
    init_src = inspect.getsource(wrapper.BraxDomainRandomizationVmapWrapper.__init__)
    return {
        "randomized_fields": randomized,
        "floor_mu_min_max_over_512": [float(mu.min()), float(mu.max())],
        "dr_sampled_in_wrapper_init_only": "randomization_fn(self.mjx_model)" in init_src,
    }


def _ppo_facts() -> dict:
    cfg = locomotion_params.brax_ppo_config(ENV_NAME)
    return json.loads(cfg.to_json_best_effort())


def main() -> None:
    env_cfg = registry.get_default_config(ENV_NAME)
    report = {"env_name": ENV_NAME, "versions": _versions()}
    report["default_env_config"] = json.loads(env_cfg.to_json_best_effort())
    report["go1_envs_in_registry"] = sorted(n for n in registry.ALL_ENVS if n.startswith("Go1"))

    env_cfg.impl = "jax"
    env_cfg.noise_config.level = 0.0  # so obs slices can be matched exactly
    env = registry.load(ENV_NAME, config=env_cfg)
    report["model"] = _model_facts(env)
    report["obs"] = _obs_facts(env)
    report["termination"] = _termination_facts(env)
    report["domain_randomization"] = _dr_facts(env)
    report["brax_ppo_config"] = _ppo_facts()

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {os.path.normpath(OUT_PATH)}")


if __name__ == "__main__":
    main()
