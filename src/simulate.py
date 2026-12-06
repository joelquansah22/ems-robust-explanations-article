"""Trace-driven replay simulation of Brooklyn EMS calls.

Rules (Stage 2):
- Historical calls are replayed in time order; each call sits at its ZIP centroid.
- The closest idle ambulance (by OSRM time) is dispatched. Idle ambulances are
  always at their base, because ambulances return to base after each call.
- If no ambulance is idle, the call waits in a first-come-first-served queue and
  takes the next ambulance that becomes free.
- Busy time = travel + service time.
- Travel = a_t + b_t x OSRM(base, ZIP), with t the period of the call's creation time
  (the calibrated model uses one shared a, passed as the same value for every period).
- The fleet on duty follows a schedule: at each period boundary every base moves
  to its target count. Extra idle ambulances leave at once; extra busy ones leave
  when they finish their call. New ambulances start idle at their base.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
import pandas as pd


def proportional_allocation(weights: np.ndarray, fleet: int, max_per_base: int) -> np.ndarray:
    """Integer allocation proportional to weights (largest remainder), capped per base."""
    w = np.asarray(weights, dtype=float)
    if fleet > max_per_base * len(w):
        raise ValueError("fleet exceeds total base capacity")
    alloc = np.zeros(len(w), dtype=int)
    remaining = fleet
    free = np.ones(len(w), dtype=bool)
    while remaining > 0:
        share = w * free / (w * free).sum() * remaining
        add = np.minimum(np.floor(share).astype(int), max_per_base - alloc)
        if add.sum() == 0:                       # hand out one unit by largest remainder
            rem = np.where(free, share - np.floor(share), -1.0)
            add = np.zeros_like(alloc)
            add[int(np.argmax(rem))] = 1
        alloc += add
        remaining -= int(add.sum())
        free = alloc < max_per_base
    return alloc


@dataclass
class SimResult:
    travel_min: np.ndarray   # simulated travel time per call
    wait_min: np.ndarray     # time from call creation to ambulance assignment
    osrm_min: np.ndarray     # OSRM time of the base-ZIP pair actually used
    base_idx: np.ndarray     # base of the ambulance sent


def simulate(t_min: np.ndarray, zip_idx: np.ndarray, period_idx: np.ndarray,
             osrm: np.ndarray, a: np.ndarray, b: np.ndarray, service_min: float,
             shift_times: np.ndarray, shift_targets: np.ndarray) -> SimResult:
    """Replay calls and return per-call travel, wait, OSRM time and serving base.

    t_min: call creation times in minutes, sorted ascending.
    zip_idx, period_idx: integer index of each call's ZIP and period.
    osrm: OSRM minutes, rows = bases, columns = ZIPs.
    a, b: offset (minutes) and multiplier per period index.
    The replay has no randomness, so equal inputs always give equal results.
    shift_times: sorted times (minutes) at which the on-duty targets change; the
        first must be <= t_min[0]. shift_targets[s] is the per-base target from shift_times[s].
    """
    n = len(t_min)
    order = np.argsort(osrm, axis=0, kind="stable").T      # per ZIP: bases nearest first
    n_bases = osrm.shape[0]
    target = np.zeros(n_bases, dtype=int)
    active = np.zeros(n_bases, dtype=int)                   # on duty (idle + busy)
    idle = np.zeros(n_bases, dtype=int)
    travel, wait, used = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    base_of = np.full(n, -1, dtype=int)
    busy: list[tuple[float, int]] = []                      # (free time, base)
    queue: list[int] = []                                   # waiting call indices (FIFO)
    qhead = 0
    sp = 0                                                  # next shift change

    def dispatch(c: int, bi: int, now: float) -> None:
        o = osrm[bi, zip_idx[c]]
        tr = a[period_idx[c]] + b[period_idx[c]] * o
        travel[c], wait[c], used[c], base_of[c] = tr, now - t_min[c], o, bi
        heapq.heappush(busy, (now + tr + service_min, bi))

    def closest_idle(c: int) -> int:
        for bi in order[zip_idx[c]]:
            if idle[bi] > 0:
                return bi
        return -1

    def serve_queue(now: float) -> None:
        nonlocal qhead
        while qhead < len(queue) and idle.any():
            c = queue[qhead]
            bi = closest_idle(c)
            idle[bi] -= 1
            dispatch(c, bi, now)
            qhead += 1

    def change_shift(now: float, new_target: np.ndarray) -> None:
        target[:] = new_target
        add = np.maximum(target - active, 0)
        active[:] += add
        idle[:] += add
        drop = np.minimum(idle, np.maximum(active - target, 0))
        idle[:] -= drop
        active[:] -= drop
        serve_queue(now)

    def finish(now: float, bi: int) -> None:
        nonlocal qhead
        if active[bi] > target[bi]:                         # off duty after this call
            active[bi] -= 1
        elif qhead < len(queue):
            dispatch(queue[qhead], bi, now)
            qhead += 1
        else:
            idle[bi] += 1

    def advance_to(t: float) -> None:
        nonlocal sp
        while True:
            nb = busy[0][0] if busy else np.inf
            ns = shift_times[sp] if sp < len(shift_times) else np.inf
            if min(nb, ns) > t:
                return
            if ns <= nb:
                change_shift(ns, shift_targets[sp])
                sp += 1
            else:
                ft, bi = heapq.heappop(busy)
                finish(ft, bi)

    for c in range(n):
        advance_to(t_min[c])
        bi = closest_idle(c)
        if bi >= 0:
            idle[bi] -= 1
            dispatch(c, bi, t_min[c])
        else:
            queue.append(c)
    while qhead < len(queue):                               # serve anyone still queued
        nxt = min(busy[0][0] if busy else np.inf,
                  shift_times[sp] if sp < len(shift_times) else np.inf)
        if nxt == np.inf:                                   # nobody left to serve them
            break
        advance_to(nxt)
    return SimResult(travel, wait, used, base_of)


def prepare_calls(calls: pd.DataFrame, zips: list[str], periods: pd.DataFrame,
                  period_names: list[str], t0: pd.Timestamp) -> pd.DataFrame:
    """Add minutes since t0, ZIP index, day type and period index to a call table."""
    c = calls.sort_values("incident_datetime").reset_index(drop=True).copy()
    c["t_min"] = (c["incident_datetime"] - t0).dt.total_seconds() / 60.0
    c["zip_idx"] = c["zipcode"].map({z: i for i, z in enumerate(zips)})
    c = c.join(label_hours(c["incident_datetime"], periods))
    c["period_idx"] = c["period"].map({p: i for i, p in enumerate(period_names)})
    if c[["zip_idx", "period_idx"]].isna().any().any():
        raise ValueError("calls with unknown ZIP or period")
    return c


def label_hours(ts: pd.Series, periods: pd.DataFrame) -> pd.DataFrame:
    """Day type (Saturday/Sunday = weekend), hour of day and period for each timestamp."""
    out = pd.DataFrame({"day_type": np.where(ts.dt.dayofweek >= 5, "weekend", "weekday"),
                        "hour_of_day": ts.dt.hour.to_numpy()}, index=ts.index)
    look = periods.set_index(["day_type", "hour_of_day"])["period"]
    out["period"] = look.reindex(pd.MultiIndex.from_frame(out[["day_type", "hour_of_day"]])).to_numpy()
    return out


def shift_schedule(start: pd.Timestamp, end: pd.Timestamp, periods: pd.DataFrame,
                   targets: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Times (minutes from start) where the period changes, and the target fleet from then on."""
    hours = pd.Series(pd.date_range(start, end, freq="h", inclusive="left"))
    lab = label_hours(hours, periods)["period"].to_numpy()
    change = np.r_[True, lab[1:] != lab[:-1]]
    times = ((hours[change] - start).dt.total_seconds() / 60.0).to_numpy()
    return times, np.array([targets[p] for p in lab[change]])
