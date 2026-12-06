"""Mean-demand explanation of one setting, as parallel tasks.

loss_task:      Z_opt - Z_con for forcing one extra ambulance at a base.
select_marginal: the n smallest losses at least min_loss_factor x tolerance, excluding listed
                 bases and bases at max_per_base.
assemble:       Stage 4-format tables from the per-direction and tie results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import counterfactual as cf


def loss_task(inst, base: str, x_star: int, z_opt: float, max_per_base: int) -> dict:
    if x_star >= max_per_base:
        return {"zipcode": base, "x_star": x_star, "z_con": None, "loss": float("inf"), "solve_s": None,
                "time_limit_hits": 0}
    sol = cf.solve(inst, inst.d(), inst.coverage(), inst.q(), {base: x_star + 1})
    return {"zipcode": base, "x_star": x_star, "z_con": sol.objective, "loss": z_opt - sol.objective,
            "solve_s": sol.solve_s, "time_limit_hits": int(sol.hit_time_limit)}


def select_marginal(losses: list[dict], cfg: dict, z_opt: float) -> pd.DataFrame:
    L = pd.DataFrame(losses).set_index("zipcode")
    L["loss"] = L["loss"].astype(float)
    tol = cfg["solver"]["mip_gap"] * z_opt
    min_loss = cfg["marginal"]["min_loss_factor"] * tol
    L["trivial_at_zero"] = L["loss"] <= (1 - cfg["counterfactual"]["alpha"]) * z_opt
    L["eligible"] = (~L.index.isin(cfg["marginal"]["exclude"])) & (L["x_star"] < cfg["max_per_base"]) \
        & (L["loss"] >= min_loss) & (~L["trivial_at_zero"])
    L["note"] = np.select(
        [L.index.isin(cfg["marginal"]["exclude"]), L["x_star"] >= cfg["max_per_base"], L["loss"] < min_loss],
        ["excluded (isolated)", "at max_per_base", "loss below 100 x tolerance"], "")
    L = L.sort_values("loss")
    sel = list(L[L["eligible"]].index[: cfg["n_marginal_bases"]])
    L["selected"] = L.index.isin(sel)
    return L


def assemble(sel: list[str], x_star: dict, L: pd.DataFrame, dres: dict, names: list[str], features: list[str],
             floor: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counterfactual table and per-direction table in the Stage 4 format."""
    rows, drows = [], []
    for z in sel:
        res = [dres[z, n] for n in names]
        c = cf.combine(z, x_star[z], res)
        best = next((d for d in res if d["direction"] == c["best_direction"]), None)
        m = c["magnitude"] or {}
        rows.append({"zipcode": z, "x_star": x_star[z], "loss": L.loc[z, "loss"],
                     "best_direction": c["best_direction"],
                     "support": "{" + ", ".join(c["support"]) + "}" if c["support"] else "none within bounds",
                     **{f"delta_{f}": m.get(f, np.nan) for f in features}, "norm": c["norm"],
                     "valid_directions": ", ".join(c["valid_directions"]),
                     "at_bound": bool(best and np.isclose(best["step"], 1.0)),
                     "at_floor": bool(best and np.isclose(best["step"], floor)),
                     "solves": c["solves"], "runtime_s": c["runtime_s"], "time_limit_hits": c["time_limit_hits"]})
        drows += [{"zipcode": z, "direction": d["direction"], "valid": d["valid"], "step": d.get("step"),
                   "norm": d.get("norm"), "solves": d["solves"], "runtime_s": d.get("runtime_s")} for d in res]
    return pd.DataFrame(rows), pd.DataFrame(drows)
