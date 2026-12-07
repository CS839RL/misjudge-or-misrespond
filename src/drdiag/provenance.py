"""What produced a result: package versions, git commit, device. Recorded with every run and saved state."""

import os
import platform
import subprocess
from importlib import metadata

import jax

VERSION_PKGS = ("playground", "jax", "jaxlib", "mujoco", "mujoco-mjx", "brax", "flax")


def versions() -> dict[str, str]:
    return {p: metadata.version(p) for p in VERSION_PKGS}


def git_commit() -> str:
    """HEAD (+ "-dirty"); on CHTC, where jobs run from a tarball, the commit package_code.sh recorded."""
    if os.environ.get("DRDIAG_GIT_COMMIT"):
        return os.environ["DRDIAG_GIT_COMMIT"]
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def device_kind() -> str:
    return jax.devices()[0].device_kind


def cpu_model() -> str:
    """The processor's model name. On CPU, XLA compiles for the host's instruction set, so a fall
    collected on one CPU model does not replay bitwise on another, though both report device kind
    "cpu" (06 Q37)."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"

