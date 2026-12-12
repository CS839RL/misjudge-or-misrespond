"""Side-by-side video: the same episode (same start State, same property value) under two forward commands,
one that falls and one that does not (docs/06 Q40 B). CPU is fine: it re-simulates, it does not replay CHTC
fall States (those only replay on the GPU model that collected them).

    uv run python scripts/make_fall_video.py --run_dir chtc_results/rma_friction_s0/student --value 0.1 \
        --out results/videos/friction_mu010_cmd.mp4

Searches --n_envs episodes for one that falls under --vx_a but survives --vx_b, picks the one whose fall
comes latest (so the walking before it is visible), and renders both from the start to the fall + --tail_s.
The command is fixed for the whole episode: nothing in the policy detects the hard condition.
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jp
import mediapy
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from drdiag.analysis import record as record_mod
from drdiag.analysis import replay
from drdiag.envs import go1
from drdiag.policies import mlp_history
from drdiag.train import stock


def rollout(stepper, state, steps):
    qpos, done = [], []
    for _ in range(steps):
        state, out = stepper.step(state)
        qpos.append(np.asarray(state.data.qpos))
        done.append(np.asarray(state.done))
    return np.stack(qpos), np.stack(done).astype(bool)  # (T, N, nq), (T, N)


def first_true(done):
    hit = done.any(0)
    return np.where(hit, done.argmax(0), -1)


def font(size):
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def label(frame, lines, color):
    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 30 + 22 * (len(lines) - 1)], fill=(255, 255, 255))
    for i, (text, size) in enumerate(lines):
        d.text((10, 6 + 22 * i), text, fill=color if i == 0 else (60, 60, 60), font=font(size))
    return np.asarray(img)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--value", type=float, required=True, help="property value (e.g. friction mu)")
    p.add_argument("--vx_a", type=float, default=1.0, help="command that falls")
    p.add_argument("--vx_b", type=float, default=0.5, help="command that should not")
    p.add_argument("--n_envs", type=int, default=32)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--tail_s", type=float, default=1.5, help="seconds shown after the fall (left robot frozen at its fall)")
    p.add_argument("--min_fall_s", type=float, default=3.0, help="prefer falls after this time")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--title", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    env, networks, params, rec = stock.load_networks(args.run_dir)
    penv = record_mod.property_eval(rec["run_cfg"], env)
    policy = mlp_history.make_inference_fn(networks)(params, deterministic=True)
    stepper = replay.Stepper(penv.venv, env.unwrapped, policy)
    steps = int(round(args.seconds / env.dt))
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(args.seed), i))(jp.arange(args.n_envs))
    state0 = jax.jit(penv.venv.reset_at)(keys, jp.full((args.n_envs,), args.value, jp.float32))

    print(f"{args.n_envs} episodes at {penv.name} = {args.value}, {args.seconds:g} s, commands {args.vx_a} and {args.vx_b} m/s")
    qa, da = rollout(stepper, go1.set_fixed_command(state0, args.vx_a), steps)
    qb, db = rollout(stepper, go1.set_fixed_command(state0, args.vx_b), steps)
    fa, fb = first_true(da), first_true(db)
    print(f"falls: {(fa >= 0).sum()} at {args.vx_a} m/s, {(fb >= 0).sum()} at {args.vx_b} m/s")
    cand = np.flatnonzero((fa >= 0) & (fb < 0))
    if not len(cand):
        raise SystemExit("no episode falls under vx_a and survives vx_b: try more --n_envs or another --value")
    late = cand[fa[cand] * env.dt >= args.min_fall_s]
    pick = (late if len(late) else cand)[np.argmax(fa[late if len(late) else cand])]
    fall_s = (fa[pick] + 1) * env.dt
    print(f"episode {pick}: falls at {fall_s:.2f} s with {args.vx_a} m/s, survives {args.seconds:g} s with {args.vx_b} m/s "
          f"({len(cand)} such episodes)")

    m = env.unwrapped.mj_model
    data = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, args.height, args.width)
    # Follow the trunk at a fixed viewing angle (a body-mounted camera tumbles with the robot when it falls).
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = m.body("trunk").id
    cam.distance, cam.azimuth, cam.elevation = 1.6, 135.0, -20.0
    end = min(steps, fa[pick] + int(round(args.tail_s / env.dt)) + 1)
    every = 2  # 50 Hz control -> 25 fps
    title = args.title or f"{penv.name} = {args.value:g} {penv.unit}".strip()
    frames = []
    for t in range(0, end, every):
        tiles = []
        # The left robot is frozen at its fall: the stock scene collides feet only (CLAUDE.md §8), so a fallen
        # trunk would sink through the floor, and the episode ends at the fall anyway.
        for q, vx, fell, ti in ((qa, args.vx_a, t >= fa[pick], min(t, fa[pick])), (qb, args.vx_b, False, t)):
            data.qpos[:] = q[ti, pick]
            mujoco.mj_forward(m, data)
            renderer.update_scene(data, camera=cam)
            status = f"FELL at {fall_s:.1f} s" if fell else "walking"
            color = (190, 30, 30) if fell else (20, 110, 50)
            tiles.append(label(renderer.render(), [(f"Command {vx:g} m/s: {status}", 18), (f"t = {t * env.dt:4.1f} s", 15)], color))
        row = np.concatenate([tiles[0], np.full((args.height, 6, 3), 255, np.uint8), tiles[1]], axis=1)
        head = np.full((34, row.shape[1], 3), 255, np.uint8)
        head = label(head, [(f"{title}: same start, same policy, only the commanded speed differs", 17)], (20, 20, 20))
        frames.append(np.concatenate([head, row], axis=0))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mediapy.write_video(str(out), frames, fps=int(round(1 / (env.dt * every))))
    print(f"wrote {out} ({len(frames)} frames, {len(frames) * env.dt * every:.1f} s)")


if __name__ == "__main__":
    main()
