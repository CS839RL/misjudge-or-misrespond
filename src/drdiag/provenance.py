"""What produced a result: package versions, git commit, device. Recorded with every run and saved state."""

import subprocess
from importlib import metadata

import jax

VERSION_PKGS = ("playground", "jax", "jaxlib", "mujoco", "mujoco-mjx", "brax", "flax")


def versions() -> dict[str, str]:
    return {p: metadata.version(p) for p in VERSION_PKGS}


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def device_kind() -> str:
    return jax.devices()[0].device_kind
