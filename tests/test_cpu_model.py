"""A fall collected on one CPU model must not be replayed on another (06 Q37)."""

import pandas as pd
import pytest

from drdiag import provenance
from drdiag.analysis import diagnose
from drdiag.envs import state_io


def test_cpu_model_is_recorded():
    assert isinstance(provenance.cpu_model(), str) and provenance.cpu_model()


@pytest.mark.skipif(provenance.device_kind() != "cpu", reason="CPU-only check")
def test_replay_refuses_another_cpu_model(tmp_path):
    meta = {"device_kind": "cpu", "cpu_model": "Some Other CPU @ 1.0GHz"}
    with pytest.raises(RuntimeError):
        state_io.check_replayable(meta)
    state_io.check_replayable({"device_kind": "cpu", "cpu_model": provenance.cpu_model()})
    state_io.check_replayable({"device_kind": "cpu"})  # older states: no model recorded, allowed

    pd.DataFrame({"has_state": [True], "region": ["beyond"], "delta_s": [0.5], "device_kind": ["cpu"],
                  "cpu_model": ["Some Other CPU @ 1.0GHz"]}).to_parquet(tmp_path / "falls.parquet")
    with pytest.raises(ValueError, match="processor model"):
        diagnose.diagnose(None, None, None, {"run_cfg": {}}, tmp_path, {}, diagnose.Settings())
