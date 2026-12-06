"""Tests for the checkpointing parallel runner."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import parallel  # noqa: E402
import helpers_parallel as hp  # noqa: E402

CFG = {"n_jobs": 2, "parallel": {"backend": "loky", "task_timeout_s": 2, "max_restarts": 1}}


def test_runs_and_reuses_checkpoints(tmp_path):
    tasks = [(tmp_path / f"t{i}.json", hp.square, (i,)) for i in range(4)]
    out, r = parallel.run_tasks(tasks, CFG, tmp_path / "log.txt")
    assert [o["y"] for o in out] == [0, 1, 4, 9] and r == 0
    (tmp_path / "t2.json").write_text('{"x": 2, "y": -1}')            # checkpoint is reused, not recomputed
    out, _ = parallel.run_tasks(tasks, CFG, tmp_path / "log.txt")
    assert out[2]["y"] == -1


def test_hang_restarts_then_stops(tmp_path):
    tasks = [(tmp_path / "ok.json", hp.square, (3,)), (tmp_path / "hang.json", hp.sleepy, (30,))]
    with pytest.raises(parallel.TooManyRestarts):
        parallel.run_tasks(tasks, CFG, tmp_path / "log.txt")
    assert "TIMEOUT" in (tmp_path / "log.txt").read_text()
    assert not (tmp_path / "hang.json").exists()
