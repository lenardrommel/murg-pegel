"""One update cycle: read gauges, store, forecast, verify, notify, write web JSON.

    python -m pegel.run --data data/murg
"""

from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from pathlib import Path

from . import forecast, gp, hvz, notify
from .store import Store

CONFIG = Path(__file__).with_name("config.json")
LEADS_H = [3, 6, 12, 24, 48, 72]


def r(x: float | None, nd: int = 2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(x, nd)


def sum_series(cfg: dict, rows, tol: int = 15 * 60) -> list[tuple[int, float, dict[str, float]]]:
    """Combined discharge at every timestamp where all summed gauges have a value."""
    keys = [k for k, s in cfg["stations"].items() if s.get("in_sum")]
    by_station: dict[str, dict[int, float]] = {k: {} for k in keys}
    for t, s, _, q in rows:
        if s in by_station and q is not None:
            by_station[s][t] = q
    base = sorted(by_station[keys[0]])
    out = []
    for t in base:
        parts = {keys[0]: by_station[keys[0]][t]}
        for k in keys[1:]:
            if t in by_station[k]:
                parts[k] = by_station[k][t]
            else:
                near = [u for u in by_station[k] if abs(u - t) <= tol]
                if not near:
                    break
                parts[k] = by_station[k][min(near, key=lambda u: abs(u - t))]
        else:
            out.append((t, sum(parts.values()), parts))
    return out


def nearest(series: list[tuple[int, float, dict]], t: int, tol: int = 20 * 60) -> float | None:
    best = None
    for ts, q, _ in series:
        if abs(ts - t) <= tol and (best is None or abs(ts - t) < best[0]):
            best = (abs(ts - t), q)
    return best[1] if best else None


def verify(store: Store, cfg: dict, sums, fc: dict | None, q_now: float | None, now: int) -> dict:
    """Keep each issued forecast's median at fixed leads and score it against the
    gauge once the time has passed. Persistence (\"stays as it is now\") is the
    baseline any forecast has to beat."""
    log = store.load("verification.json", [])
    if fc and q_now is not None:
        t_idx = {t: i for i, t in enumerate(fc["t"])}
        issued_h = now // 3600 * 3600
        entry = {"t0": issued_h, "q0": r(q_now), "p50": {}, "p10": {}, "p90": {}, "hbv": {}}
        for lead in LEADS_H:
            i = t_idx.get(issued_h + lead * 3600)
            if i is not None:
                entry["p50"][str(lead)] = r(fc["p50"][i])
                entry["hbv"][str(lead)] = r(fc.get("p50_hbv", fc["p50"])[i])
                entry["p10"][str(lead)] = r(fc["p10"][i])
                entry["p90"][str(lead)] = r(fc["p90"][i])
        # One entry per hour is plenty.
        if not log or log[-1]["t0"] != issued_h:
            log.append(entry)
    log = [e for e in log if e["t0"] >= now - 120 * 86400]
    store.save("verification.json", log, compact=True)

    thr = next(lvl["min"] for lvl in cfg["levels"] if lvl["key"] == cfg["notify"]["forecast_threshold_key"])
    skill = {}
    for lead in LEADS_H:
        k = str(lead)
        err_m, err_p, err_h, inside, hits, n = [], [], [], 0, 0, 0
        for e in log:
            if k not in e["p50"] or e["p50"][k] is None or e["q0"] is None:
                continue
            obs = nearest(sums, e["t0"] + lead * 3600)
            if obs is None:
                continue
            n += 1
            err_m.append(abs(e["p50"][k] - obs))
            err_p.append(abs(e["q0"] - obs))
            hbv = e.get("hbv", {}).get(k)
            err_h.append(abs((hbv if hbv is not None else e["p50"][k]) - obs))
            if e["p10"].get(k) is not None and e["p10"][k] <= obs <= e["p90"][k]:
                inside += 1
            hits += (e["p50"][k] >= thr) == (obs >= thr)
        if n:
            mae_m, mae_p = sum(err_m) / n, sum(err_p) / n
            skill[k] = {
                "n": n,
                "mae": r(mae_m),
                "mae_persistence": r(mae_p),
                "mae_hbv": r(sum(err_h) / n),
                "coverage_80": r(inside / n),
                "threshold_accuracy": r(hits / n),
            }
    return skill


def gp_layer(cfg: dict, store: Store, fc: dict, q_now: float, trend: float | None, now: int) -> None:
    """Log this forecast's features for training, then apply a validated GP correction."""
    now_h = now // 3600 * 3600
    log = store.load("gp_log.json", [])
    if not log or log[-1]["t0"] != now_h:
        log.append(gp.log_entry(fc, q_now, trend, now_h))
    log = [e for e in log if e["t0"] >= now - 365 * 86400]
    store.save("gp_log.json", log, compact=True)

    info = store.load("gp.json", {})
    model = gp.load(info)
    if model is None:
        fc["gp_info"] = {"active": False, "reason": info.get("reason", "noch nicht trainiert"), "pairs": info.get("pairs", 0)}
        return
    samples, mu = gp.apply(model, info, fc, q_now, trend, now_h)
    fc["p50_hbv"] = fc["p50"]
    fc.update(forecast.summarize(cfg, samples, len(fc["t"])))
    fc["gp_info"] = {
        "active": True,
        "trained": info.get("trained"),
        "validation": {k: v for k, v in info.get("validation", {}).items() if k != "by_lead"},
        "mean_correction": [round(x, 3) for x in mu],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/murg")
    ap.add_argument("--no-forecast", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text())
    store = Store(args.data)
    now = int(time.time())

    # 1. Gauges ------------------------------------------------------------
    by_id = {s["id"]: k for k, s in cfg["stations"].items()}
    readings = hvz.fetch(cfg["hvz_url"])
    rows, current = [], {}
    for sid, key in by_id.items():
        rd = readings.get(sid)
        if rd is None:
            print(f"warning: station {sid} missing from HVZ data")
            continue
        t = rd.q_time or rd.w_time
        current[key] = {
            "id": sid,
            "name": cfg["stations"][key]["name"],
            "river": cfg["stations"][key]["river"],
            "in_sum": cfg["stations"][key].get("in_sum", False),
            "t": int(t.timestamp()) if t else None,
            "w": rd.w_cm,
            "q": rd.q_m3s,
            "stale": rd.stale,
            "mq": rd.mq,
            "mnq": rd.mnq,
        }
        if t and not rd.stale:
            rows.append((int(t.timestamp()), key, rd.w_cm, rd.q_m3s))
    added = store.append_readings(rows)
    print(f"stored {added} new readings")

    since = now - 120 * 86400
    sums = sum_series(cfg, store.readings(since))
    latest = sums[-1] if sums else None
    q_now = latest[1] if latest and now - latest[0] < 3 * 3600 else None
    trend = None
    if latest:
        back = nearest(sums, latest[0] - 3 * 3600, tol=45 * 60)
        if back is not None:
            trend = (latest[1] - back) / 3

    # 2. Forecast ------------------------------------------------------------
    fc = None
    if not args.no_forecast:
        try:
            params = store.load("params.json", {}).get("params", {})
            latest_q = {
                k: v["q"] for k, v in current.items()
                if v["in_sum"] and v["q"] is not None and not v["stale"] and v["t"] and now - v["t"] < 3 * 3600
            }
            fc = forecast.run(cfg, store, params, now, latest_q)
        except Exception:
            traceback.print_exc()
            print("forecast failed; publishing observations only")
    if fc and q_now is not None:
        try:
            gp_layer(cfg, store, fc, q_now, trend, now)
        except Exception:
            traceback.print_exc()
            print("GP layer failed; publishing the raw HBV forecast")

    # 3. Verification and notifications --------------------------------------
    skill = verify(store, cfg, sums, fc, q_now, now)
    state = store.load("state.json", {})
    state = notify.check(cfg, state, q_now, latest[0] if latest else now, fc)
    store.save("state.json", state)

    # 4. Web payload ----------------------------------------------------------
    hist_from = now - cfg["web_history_days"] * 86400
    recent = [s for s in sums if s[0] >= hist_from]
    keys = [k for k, s in cfg["stations"].items() if s.get("in_sum")]
    level_idx = notify.level_index(cfg["levels"], q_now) if q_now is not None else None
    calib = store.load("params.json", {})

    payload = {
        "generated": now,
        "river": cfg["river"],
        "description": cfg["description"],
        "levels": cfg["levels"],
        "stations": current,
        "now": {
            "t": latest[0] if latest else None,
            "q": r(q_now),
            "level": cfg["levels"][level_idx]["key"] if level_idx is not None else None,
            "trend_per_h": r(trend, 3),
        },
        "obs": {
            "t": [s[0] for s in recent],
            "sum": [r(s[1]) for s in recent],
            **{k: [r(s[2][k]) for s in recent] for k in keys},
        },
        "forecast": None,
        "skill": skill,
        "calibration": {k: v for k, v in calib.items() if k != "params"},
    }
    if fc:
        payload["forecast"] = {
            "issued": fc["issued"],
            "members": fc["members"],
            "t": fc["t"],
            **{p: [r(x) for x in fc[p]] for p in ("p10", "p25", "p50", "p75", "p90")},
            "components_p50": {k: [r(x) for x in v] for k, v in fc["components_p50"].items()},
            "exceed": {k: [r(x) for x in v] for k, v in fc["exceed"].items()},
            "p50_hbv": [r(x) for x in fc["p50_hbv"]] if "p50_hbv" in fc else None,
            "gp": fc.get("gp_info"),
        }
    store.save("latest.json", payload, compact=True)
    print(f"now: {q_now} m³/s, level {payload['now']['level']}, forecast={'yes' if fc else 'no'}")


if __name__ == "__main__":
    main()
