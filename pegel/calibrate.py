"""Nightly re-fit of the model parameters against the readings collected so far.

    python -m pegel.calibrate --data data/murg

Starts from the priors in config.json (fitted to the long-term HVZ statistics
MQ, MNQ and HQ2) and only moves away from them as far as the observed data
justify: the pull back towards the prior weakens as the record grows. A new
parameter set is only adopted if it beats the prior on the observations.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import random
import time
from datetime import datetime, timedelta, timezone

from . import gp, weather
from .model import BOUNDS, DEFAULT_PARAMS, LOG_PARAMS, Catchment
from .run import CONFIG, sum_series
from .store import Store, hourly

FREE = ["pcf", "fc", "lp", "beta", "k0", "uzl", "k1", "perc", "k2", "maxbas", "tt", "cfmax"]
MIN_HOURS = 240        # ~10 days of readings before calibrating at all
SPINUP_DAYS = 90


def nse(sim: list[float], obs: list[float]) -> float:
    m = sum(obs) / len(obs)
    den = sum((o - m) ** 2 for o in obs) or 1e-9
    return 1 - sum((s - o) ** 2 for s, o in zip(sim, obs)) / den


def score(c: Catchment, w: dict, obs_h: dict[int, float]) -> float:
    """Mean of NSE on sqrt(Q) and log(Q): weights both floods and low flows,
    which matter here because the interesting range is 10-60 m³/s on top of a
    low base flow."""
    st = c.initial_state(None)  # 90 days of spin-up make the start state irrelevant
    sim, ob = [], []
    for i, t in enumerate(w["t"]):
        q = c.step(st, w["precip"][i], w["temp"][i], t)
        if t in obs_h:
            sim.append(max(q, 1e-3))
            ob.append(max(obs_h[t], 1e-3))
    if len(ob) < MIN_HOURS // 2:
        return -9.0
    s1 = nse([math.sqrt(x) for x in sim], [math.sqrt(x) for x in ob])
    s2 = nse([math.log(x) for x in sim], [math.log(x) for x in ob])
    return 0.5 * (s1 + s2)


def penalty(p: dict, prior: dict, weight: float) -> float:
    tot = 0.0
    for k in FREE:
        lo, hi = BOUNDS[k]
        if k in LOG_PARAMS:
            d = math.log(p[k] / prior[k]) / math.log(hi / lo)
        else:
            d = (p[k] - prior[k]) / (hi - lo)
        tot += d * d
    return weight * tot


def fit(c_area: float, prior: dict, w: dict, obs_h: dict[int, float], iters: int, seed: int = 0) -> tuple[dict, float, float]:
    rng = random.Random(seed)
    n_hours = len(obs_h)
    # Strong pull to the prior with 10 days of data, fading over ~6 months.
    weight = 2.0 * min(1.0, 240 / n_hours) + 0.1

    def obj(p: dict) -> tuple[float, float]:
        s = score(Catchment(c_area, p), w, obs_h)
        return s - penalty(p, prior, weight), s

    best = dict(prior)
    best_obj, prior_score = obj(best)
    best_score = prior_score
    step = 0.4
    for it in range(iters):
        cand = dict(best)
        for k in rng.sample(FREE, 3):
            lo, hi = BOUNDS[k]
            if k in LOG_PARAMS:
                v = cand[k] * math.exp(rng.gauss(0, step))
            else:
                v = cand[k] + rng.gauss(0, step * (hi - lo) / 3)
            cand[k] = min(hi, max(lo, v))
        o, s = obj(cand)
        if o > best_obj:
            best, best_obj, best_score = cand, o, s
        if it == iters // 2:
            step = 0.15
    return best, best_score, prior_score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/murg")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--skip-gp", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(CONFIG.read_text())
    store = Store(args.data)
    now = int(time.time())
    result = store.load("params.json", {"params": {}})
    result.setdefault("params", {})

    for key, s in cfg["stations"].items():
        if not s.get("in_sum"):
            continue
        obs = store.q_series(key, now - 400 * 86400)
        obs_h = hourly(obs)
        if len(obs_h) < MIN_HOURS:
            print(f"{key}: only {len(obs_h)} h of readings, keeping priors")
            continue
        first = min(obs_h)
        start = datetime.fromtimestamp(first, timezone.utc) - timedelta(days=SPINUP_DAYS)
        end = datetime.fromtimestamp(now, timezone.utc)
        w = weather.historical(s["weather_points"], start.date().isoformat(), end.date().isoformat())
        obs_h = {t: q for t, q in obs_h.items() if t <= w["t"][-1]}

        prior = {**DEFAULT_PARAMS, **s.get("prior_params", {})}
        best, best_score, prior_score = fit(s["area_km2"], prior, w, obs_h, args.iters)
        print(f"{key}: score prior {prior_score:.3f} -> fitted {best_score:.3f} on {len(obs_h)} h")
        adopted = best_score > prior_score + 0.01
        if adopted:
            result["params"][key] = {k: round(v, 5) for k, v in best.items()}
        else:
            result["params"].pop(key, None)
        result[key] = {
            "updated": now,
            "hours": len(obs_h),
            "score_prior": round(prior_score, 3),
            "score_fitted": round(best_score, 3),
            "adopted": adopted,
        }
    store.save("params.json", result)

    # GP error layer, trained on logged forecasts against the summed readings.
    if not args.skip_gp:
        sums = sum_series(cfg, store.readings(now - 400 * 86400))
        ts = [x[0] for x in sums]

        def obs_at(t: int, tol: int = 20 * 60) -> float | None:
            i = bisect.bisect_left(ts, t)
            best = min((j for j in (i - 1, i) if 0 <= j < len(ts)), key=lambda j: abs(ts[j] - t), default=None)
            return sums[best][1] if best is not None and abs(ts[best] - t) <= tol else None

        info = gp.train(store.load("gp_log.json", []), obs_at)
        store.save("gp.json", info, compact=True)
        val = info.get("validation", {})
        print(f"GP: active={info['active']} pairs={info['pairs']} "
              f"mae_hbv={val.get('mae_hbv')} mae_gp={val.get('mae_gp')} {info.get('reason', '')}")


if __name__ == "__main__":
    main()
