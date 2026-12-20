"""Ensemble discharge forecast for the sum of the configured sub-catchments."""

from __future__ import annotations

from . import weather
from .model import Catchment, State
from .store import Store, hourly

NUDGE = 0.5  # fraction of the log-error removed at each hourly observation


def quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def spin_up(c: Catchment, past: dict, obs_h: dict[int, float], now_h: int) -> tuple[State, float | None]:
    """Run the model through the past weather, assimilating observations."""
    first_obs = next((obs_h[t] for t in past["t"] if t in obs_h), None)
    st = c.initial_state(first_obs)
    idx = [i for i, t in enumerate(past["t"]) if t <= now_h]
    sim = None
    for i in idx:
        t = past["t"][i]
        sim = c.step(st, past["precip"][i], past["temp"][i], t)
        if t in obs_h and sim > 1e-6:
            ratio = (obs_h[t] / sim) ** (1.0 if t == now_h else NUDGE)
            Catchment.scale(st, ratio)
            sim *= max(0.2, min(5.0, ratio))
    return st, sim


def run(cfg: dict, store: Store, params: dict, now: int, latest_q: dict[str, float]) -> dict:
    fc_cfg = cfg["forecast"]
    now_h = now // 3600 * 3600
    since = now_h - fc_cfg["past_days"] * 86400

    members_by_station: dict[str, list[list[float]]] = {}
    times: list[int] | None = None
    analysis: dict[str, float | None] = {}

    for key, s in cfg["stations"].items():
        if not s.get("in_sum"):
            continue
        c = Catchment(s["area_km2"], {**s.get("prior_params", {}), **params.get(key, {})})
        past = weather.past(s["weather_points"], fc_cfg["past_days"])
        obs_h = hourly(store.q_series(key, since))
        # The freshest reading usually sits between full hours; use it for the
        # final update at the current hour.
        if key in latest_q:
            obs_h[now_h] = latest_q[key]
        st, sim_now = spin_up(c, past, obs_h, now_h)
        analysis[key] = sim_now

        ens = weather.ensemble(s["weather_points"], fc_cfg["ensemble_model"], fc_cfg["forecast_days"])
        idx = [i for i, t in enumerate(ens["t"]) if t > now_h]
        t_fc = [ens["t"][i] for i in idx]
        if times is None or len(t_fc) < len(times):
            times = t_fc
        runs = []
        for mp, mt in zip(ens["precip"], ens["temp"]):
            m_st = st.copy()
            runs.append([c.step(m_st, mp[i], mt[i], ens["t"][i]) for i in idx])
        members_by_station[key] = runs

    assert times is not None
    n_t = len(times)
    n_m = min(len(r) for r in members_by_station.values())
    total = [[sum(members_by_station[k][m][h] for k in members_by_station) for h in range(n_t)] for m in range(n_m)]
    per_station_p50 = {
        k: [quantile(sorted(r[h] for r in runs[:n_m]), 0.5) for h in range(n_t)]
        for k, runs in members_by_station.items()
    }

    out = {"issued": now, "t": times, "members": n_m, "components_p50": per_station_p50}
    for name, q in (("p10", 0.1), ("p25", 0.25), ("p50", 0.5), ("p75", 0.75), ("p90", 0.9)):
        out[name] = [quantile(sorted(total[m][h] for m in range(n_m)), q) for h in range(n_t)]
    out["exceed"] = {
        lvl["key"]: [sum(total[m][h] >= lvl["min"] for m in range(n_m)) / n_m for h in range(n_t)]
        for lvl in cfg["levels"]
        if lvl["min"] > 0
    }
    return out
