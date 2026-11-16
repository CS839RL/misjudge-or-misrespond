"""The CHTC container must install exactly what uv.lock (and so the Mac / Colab install) pins."""

import re
from importlib import metadata
from pathlib import Path

from drdiag import provenance

REQS = Path(__file__).parents[1] / "scripts" / "chtc" / "requirements.txt"


def test_container_requirements_match_installed_pins():
    pins = dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)", REQS.read_text(), flags=re.M))
    for pkg in provenance.VERSION_PKGS:
        assert pins.get(pkg) == metadata.version(pkg), (
            f"{pkg}: requirements.txt has {pins.get(pkg)}, installed {metadata.version(pkg)}; regenerate with "
            "`uv export --extra cuda --no-dev --no-emit-project --format requirements-txt -o scripts/chtc/requirements.txt`"
        )
    assert pins.get("jax-cuda12-plugin") == metadata.version("jax")


def test_git_commit_from_env(monkeypatch):
    monkeypatch.setenv("DRDIAG_GIT_COMMIT", "abc123")
    assert provenance.git_commit() == "abc123"
