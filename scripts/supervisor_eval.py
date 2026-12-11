"""Closed-loop command supervisor on an RMA student (docs/06 Q37; drdiag.analysis.supervisor).

Runs the evaluation grid three times over the same episodes: always fast (1.0 m/s), always slow (0.5 m/s),
and supervised (fast until the student's own estimate says the condition is hard, then slow).

    python scripts/supervisor_eval.py --run_dir out/rma_friction_s0/student --out_dir out/supervisor/rma_friction_s0
"""

from drdiag import xla_flags

xla_flags.set_replay_flags()  # the evaluations' program family (06 Q27)

import argparse  # noqa: E402

from drdiag.analysis import supervisor as sup  # noqa: E402
from drdiag.train import stock  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--values", type=float, nargs="+", help="default: config eval.values")
    p.add_argument("--episodes_per_value", type=int, help="default: config eval")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--modes", default="fast,slow,supervised")
    p.add_argument("--threshold", type=float, help="default per property (supervisor.DEFAULTS)")
    p.add_argument("--release_margin", type=float)
    p.add_argument("--tau_s", type=float)
    p.add_argument("--fast_vx", type=float)
    p.add_argument("--slow_vx", type=float)
    p.add_argument("--batch_size", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    env, networks, params, record = stock.load_networks(args.run_dir)
    cfg = record["run_cfg"].get("eval", {})
    overrides = {k: getattr(args, k) for k in ("threshold", "release_margin", "tau_s", "fast_vx", "slow_vx")
                 if getattr(args, k) is not None}
    supervisor = sup.default_supervisor(record["run_cfg"], **overrides)
    print(supervisor, flush=True)
    df = sup.evaluate_modes(
        env, networks, params, record, args.out_dir,
        values=args.values or cfg["values"], episodes_per_value=args.episodes_per_value or cfg.get("episodes_per_value", 64),
        seconds=args.seconds, supervisor=supervisor, modes=args.modes.split(","), batch_size=args.batch_size, seed=args.seed,
    )
    t = df.groupby(["region", "mode"]).agg(fall_rate=("fell", "mean"), distance_m=("distance_m", "mean"),
                                           slow_frac=("slow_frac", "mean")).round(3)
    print(t.to_string())
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
