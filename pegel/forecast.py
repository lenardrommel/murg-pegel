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


def spin_up(c: Catchment, past: dict, obs_h: dict[int, float], now_h: int) -> tuple[State, float | None, float | None]:
    """Run the model through the past weather, assimilating observations.

    Returns the state at ``now_h``, the simulated discharge after the final
    update, and the one before it (the model's own guess for the current hour,
    used as a feature for the error model)."""
    first_obs = next((obs_h[t] for t in past["t"] if t in obs_h), None)
    st = c.initial_state(first_obs)
    idx = [i for i, t in enumerate(past["t"]) if t <= now_h]
    sim = before = None
    for i in idx:
        t = past["t"][i]
        sim = c.step(st, past["precip"][i], past["temp"][i], t)
        before = sim
        if t in obs_h and sim > 1e-6:
            ratio = (obs_h[t] / sim) ** (1.0 if t == now_h else NUDGE)
            Catchment.scale(st, ratio)
            sim *= max(0.2, min(5.0, ratio))
    return st, sim, before


def run(cfg: dict, store: Store, params: dict, now: int, latest_q: dict[str, float]) -> dict:
    fc_cfg = cfg["forecast"]
    now_h = now // 3600 * 3600
    since = now_h - fc_cfg["past_days"] * 86400

    members_by_station: dict[str, list[list[float]]] = {}
    times: list[int] | None = None
    open_loop_now = 0.0
    # Area-weighted catchment weather, for the error model's features.
    area_tot = sum(s["area_km2"] for s in cfg["stations"].values() if s.get("in_sum"))
    precip_members: list[dict[int, float]] = []
    temp_members: list[dict[int, float]] = []
    precip_past: dict[int, float] = {}

    for key, s in cfg["stations"].items():
        if not s.get("in_sum"):
            continue
        wgt = s["area_km2"] / area_tot
        c = Catchment(s["area_km2"], {**s.get("prior_params", {}), **params.get(key, {})})
        past = weather.past(s["weather_points"], fc_cfg["past_days"])
        obs_h = hourly(store.q_series(key, since))
        # The freshest reading usually sits between full hours; use it for the
        # final update at the current hour.
        if key in latest_q:
            obs_h[now_h] = latest_q[key]
        st, _, before = spin_up(c, past, obs_h, now_h)
        open_loop_now += before or 0.0
        for t, p in zip(past["t"], past["precip"]):
            if now_h - 48 * 3600 < t <= now_h:
                precip_past[t] = precip_past.get(t, 0.0) + wgt * p

        ens = weather.ensemble(s["weather_points"], fc_cfg["ensemble_model"], fc_cfg["forecast_days"])
        idx = [i for i, t in enumerate(ens["t"]) if t > now_h]
        t_fc = [ens["t"][i] for i in idx]
        if times is None or len(t_fc) < len(times):
            times = t_fc
        runs = []
        for m, (mp, mt) in enumerate(zip(ens["precip"], ens["temp"])):
            m_st = st.copy()
            runs.append([c.step(m_st, mp[i], mt[i], ens["t"][i]) for i in idx])
            if m >= len(precip_members):
                precip_members.append({})
                temp_members.append({})
            for i in idx:
                t = ens["t"][i]
                precip_members[m][t] = precip_members[m].get(t, 0.0) + wgt * mp[i]
                temp_members[m][t] = temp_members[m].get(t, 0.0) + wgt * mt[i]
        members_by_station[key] = runs

    assert times is not None
    n_t = len(times)
    n_m = min(len(r) for r in members_by_station.values())
    total = [[sum(members_by_station[k][m][h] for k in members_by_station) for h in range(n_t)] for m in range(n_m)]
    per_station_p50 = {
        k: [quantile(sorted(r[h] for r in runs[:n_m]), 0.5) for h in range(n_t)]
        for k, runs in members_by_station.items()
    }

    out = {
        "issued": now,
        "t": times,
        "members": n_m,
        "components_p50": per_station_p50,
        **summarize(cfg, [total[m] for m in range(n_m)], n_t),
        # Internal (not published): inputs for the error model.
        "_total": total,
        "_open_loop_now": open_loop_now,
        "_precip_past": precip_past,
        "_precip_p50": [quantile(sorted(pm.get(t, 0.0) for pm in precip_members[:n_m]), 0.5) for t in times],
        "_temp_p50": [quantile(sorted(tm.get(t, 0.0) for tm in temp_members[:n_m]), 0.5) for t in times],
    }
    return out


def summarize(cfg: dict, samples: list[list[float]], n_t: int) -> dict:
    """Quantiles and threshold-exceedance probabilities across samples."""
    n = len(samples)
    out: dict = {}
    cols = [sorted(samples[m][h] for m in range(n)) for h in range(n_t)]
    for name, q in (("p10", 0.1), ("p25", 0.25), ("p50", 0.5), ("p75", 0.75), ("p90", 0.9)):
        out[name] = [quantile(col, q) for col in cols]
    out["exceed"] = {
        lvl["key"]: [sum(samples[m][h] >= lvl["min"] for m in range(n)) / n for h in range(n_t)]
        for lvl in cfg["levels"]
        if lvl["min"] > 0
    }
    return out
