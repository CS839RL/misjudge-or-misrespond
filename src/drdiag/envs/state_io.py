"""Save / restore a simulator State for replay (docs/03 §3-4).

A saved State is the whole pytree: MJX data, obs (incl. the stacked history), and info, which
holds every PRNG key the env uses (`rng`, `friction_rng`, auto-reset keys) and the episode's
friction `friction_mu`. Restoring it and stepping with the same actions reproduces the original
trajectory bit for bit (tests/test_state_io.py). The policy params, incl. the observation
normalizer, are saved separately with the run (params.pkl).

Files are pickles of numpy arrays plus provenance. They are only valid with the same package
versions; bitwise replay additionally needs the same device kind (one fixed GPU model for
diagnosis, CLAUDE.md §7), which `check_replayable` enforces.
"""

import pickle
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jp

from drdiag import provenance

FORMAT = 1


def save_state(path: str | Path, state: Any, extras: dict | None = None, meta: dict | None = None) -> None:
    """`extras`: other pytrees needed to continue (e.g. a stochastic policy's action key)."""
    record = {
        "format": FORMAT,
        "state": jax.device_get(state),
        "extras": jax.device_get(extras or {}),
        "meta": {
            "versions": provenance.versions(),
            "git_commit": provenance.git_commit(),
            "device_kind": provenance.device_kind(),
            "cpu_model": provenance.cpu_model(),
            **(meta or {}),
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(record, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_state(path: str | Path) -> tuple[Any, dict, dict]:
    """Returns (state, extras, meta) with arrays on the default device. Refuses other versions."""
    with Path(path).open("rb") as f:
        record = pickle.load(f)  # only load files this project wrote
    if record.get("format") != FORMAT:
        raise ValueError(f"{path}: unknown state file format {record.get('format')}")
    if record["meta"]["versions"] != provenance.versions():
        raise ValueError(
            f"{path}: saved with {record['meta']['versions']}, running {provenance.versions()}; "
            "a restored State is only valid with the same package versions"
        )
    to_device = lambda tree: jax.tree_util.tree_map(jp.asarray, tree)  # noqa: E731
    return to_device(record["state"]), to_device(record["extras"]), record["meta"]


def check_replayable(meta: dict) -> None:
    """Bitwise replay needs the device kind the state was saved on (and the same versions)."""
    if meta["device_kind"] != provenance.device_kind():
        raise RuntimeError(
            f"state saved on {meta['device_kind']}, replaying on {provenance.device_kind()}: "
            "bitwise replay is only promised on the same device kind"
        )
    if meta["device_kind"] == "cpu" and meta.get("cpu_model") not in (None, provenance.cpu_model()):
        raise RuntimeError(
            f"state saved on CPU {meta['cpu_model']!r}, replaying on {provenance.cpu_model()!r}: XLA compiles "
            "for the host CPU, so bitwise replay needs the same processor model (06 Q37)"
        )
