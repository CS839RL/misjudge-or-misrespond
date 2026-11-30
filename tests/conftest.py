import os

# Must be set before jax initialises its backend (docs/04 §Determinism). No effect on CPU.
from drdiag import xla_flags  # noqa: E402

xla_flags.set_replay_flags()  # deterministic ops + no autotuning (06 Q27)
