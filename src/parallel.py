"""Parallel runner with checkpoints and hang protection.

Each task is (checkpoint_path, function, args). A worker runs the function and
writes its result as JSON to the checkpoint, so finished work survives a crash.
If a batch hits the per-task timeout, the affected tasks are logged, the worker
pool is killed and restarted, and the run resumes from the checkpoints. More
than `max_restarts` restarts in one stage stops the run.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor


class TooManyRestarts(RuntimeError):
    pass


def resolve_workers(n_jobs: int, n_tasks: int) -> int:
    from joblib import cpu_count
    n = n_jobs if n_jobs > 0 else max(1, cpu_count() + 1 + n_jobs)
    return max(1, min(n, n_tasks))


def _run_and_save(path: str, fn, args: tuple) -> str:
    out = fn(*args)
    Path(path).write_text(json.dumps(out, indent=1, default=float))
    return path


def run_tasks(tasks: list[tuple[Path, object, tuple]], cfg: dict, log_path: Path, force: bool = False,
              restarts_used: int = 0) -> tuple[list[dict], int]:
    """Run every task not already checkpointed; return (results in task order, restarts used)."""
    pcfg = cfg["parallel"]
    if force:
        for p, _, _ in tasks:
            Path(p).unlink(missing_ok=True)
    while True:
        pending = [(p, f, a) for p, f, a in tasks if not Path(p).exists()]
        if not pending:
            break
        # At least 2 workers: with n_jobs=1 joblib runs tasks in-process and ignores the timeout.
        workers = max(2, resolve_workers(cfg["n_jobs"], len(pending)))
        try:
            Parallel(n_jobs=workers, backend=pcfg["backend"], timeout=pcfg["task_timeout_s"])(
                delayed(_run_and_save)(str(p), f, a) for p, f, a in pending)
        except Exception as exc:                            # joblib raises TimeoutError on a hang
            if not _is_timeout(exc):
                raise
            affected = [Path(p).name for p, _, _ in pending if not Path(p).exists()]
            restarts_used += 1
            _log(log_path, f"TIMEOUT ({pcfg['task_timeout_s']} s) - restart {restarts_used}; "
                           f"{len(affected)} unfinished tasks: {affected}")
            get_reusable_executor().shutdown(wait=False, kill_workers=True)
            if restarts_used > pcfg["max_restarts"]:
                raise TooManyRestarts(f"more than {pcfg['max_restarts']} pool restarts in this stage")
            time.sleep(1)
    return [json.loads(Path(p).read_text()) for p, _, _ in tasks], restarts_used


def _is_timeout(exc: BaseException) -> bool:
    import multiprocessing
    return isinstance(exc, (TimeoutError, multiprocessing.TimeoutError)) or "TimeoutError" in type(exc).__name__


def _log(path: Path, msg: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print("  " + line, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class JobTimeUsed(Exception):
    """This job has used its share of max_job_minutes; rerun to resume from checkpoints."""


class TotalBudgetUsed(Exception):
    """The stage's cumulative runtime has passed its total limit."""


def keep_awake() -> bool:
    """Ask Windows not to idle-sleep while this process runs (no effect on lid close or elsewhere).

    Modern Standby suspended the workers mid-solve on 2026-12-04, which made HiGHS stop at its
    wall-clock time limit with a non-optimal incumbent.
    """
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    except (AttributeError, OSError):
        return False


class ChunkRunner:
    """Runs task lists in chunks, under a per-job time limit and a cumulative stage budget.

    Restarts and runtime are recorded in `state_file` (JSON) so they carry across jobs.
    """

    def __init__(self, cfg: dict, state_file: Path, log_path: Path, max_total_minutes: float,
                 job_stop_fraction: float = 0.8, chunk_per_worker: int = 4):
        self.cfg, self.state_file, self.log_path = cfg, Path(state_file), log_path
        self.t0 = time.perf_counter()
        self.stop_after = cfg["max_job_minutes"] * 60 * job_stop_fraction
        self.max_total_s = max_total_minutes * 60
        self.chunk = max(2, cfg["n_jobs"]) * chunk_per_worker
        st = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self.restarts = st.get("restarts", 0)
        self.previous_s = st.get("runtime_s", 0.0)
        self.awake = keep_awake()

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps({"restarts": self.restarts,
                                               "runtime_s": self.previous_s + self.elapsed()}))

    def run(self, name: str, tasks: list) -> list[dict]:
        from tqdm import tqdm
        pending = [t for t in tasks if not Path(t[0]).exists()]
        chunks = [pending[i:i + self.chunk] for i in range(0, len(pending), self.chunk)]
        print(f"  {name}: {len(tasks)} tasks, {len(pending)} to run", flush=True)
        for ch in tqdm(chunks, desc=name, unit="chunk", mininterval=10):
            if self.elapsed() > self.stop_after:
                self.save()
                raise JobTimeUsed(name)
            if self.previous_s + self.elapsed() > self.max_total_s:
                self.save()
                raise TotalBudgetUsed(name)
            _, self.restarts = run_tasks(ch, self.cfg, self.log_path, False, self.restarts)
            self.save()
        return [json.loads(Path(p).read_text()) for p, _, _ in tasks]
