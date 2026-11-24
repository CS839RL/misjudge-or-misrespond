"""XLA flags for anything that collects or replays falls (docs/04 §Determinism, 06 Q27).

Import and call `set_replay_flags()` at the top of a script, before jax touches a device:

    from drdiag import xla_flags; xla_flags.set_replay_flags()

  --xla_gpu_deterministic_ops=true   the same executable gives the same result run to run
  --xla_gpu_autotune_level=0         no timing-based kernel choice at compile time, so every process
                                     that compiles the same program gets the same kernels (a fall
                                     collected in one process is replayed in another)

Fall States record the flags (`REPLAY_FLAGS`); the diagnosis refuses States collected under other
flags. Training does not need them (autotuning off may slow it), so train.py does not call this.
"""

import os

REPLAY_FLAGS = ("--xla_gpu_deterministic_ops=true", "--xla_gpu_autotune_level=0")


def set_replay_flags() -> None:
    flags = os.environ.get("XLA_FLAGS", "").split()
    names = {f.split("=")[0] for f in flags}
    for f in REPLAY_FLAGS:
        if f.split("=")[0] not in names:
            flags.append(f)
    os.environ["XLA_FLAGS"] = " ".join(flags)


def active_replay_flags() -> list[str]:
    """The replay flags as currently set in XLA_FLAGS (sorted), for provenance and checks."""
    flags = os.environ.get("XLA_FLAGS", "").split()
    return sorted(f for f in flags if f.split("=")[0] in {r.split("=")[0] for r in REPLAY_FLAGS})
