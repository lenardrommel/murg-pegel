"""Precipitation and temperature from Open-Meteo (free, no key, CC BY 4.0).

Each sub-catchment is represented by a handful of grid points; the catchment
value is their plain mean. Ensemble members are kept separate so the forecast
carries the weather uncertainty through the runoff model.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

FORECAST_API = "https://api.open-meteo.com/v1/forecast"
ENSEMBLE_API = "https://ensemble-api.open-meteo.com/v1/ensemble"
HISTORICAL_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"


def _get(url: str, params: dict, retries: int = 3) -> list[dict]:
    q = urllib.parse.urlencode(params, safe=",")
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(f"{url}?{q}", headers={"User-Agent": "murg-pegel/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.load(resp)
            return data if isinstance(data, list) else [data]
        except Exception as e:  # network hiccups are common on CI runners
            last = e
            time.sleep(2 + 4 * attempt)
    raise RuntimeError(f"Open-Meteo request failed: {last}")


def _epoch(iso: str) -> int:
    return int(datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp())


def _coords(points: list[list[float]]) -> dict:
    return {
        "latitude": ",".join(f"{p[0]:.4f}" for p in points),
        "longitude": ",".join(f"{p[1]:.4f}" for p in points),
    }


def _mean(rows: list[list[float | None]]) -> list[float | None]:
    out = []
    for vals in zip(*rows):
        ok = [v for v in vals if v is not None]
        out.append(sum(ok) / len(ok) if ok else None)
    return out


def _fill(series: list[float | None], default: float) -> list[float]:
    """Fill gaps with the previous value (or a default) so the model never sees None."""
    out, prev = [], default
    for v in series:
        prev = v if v is not None else prev
        out.append(prev)
    return out


def past(points: list[list[float]], past_days: int) -> dict:
    """Best-estimate hourly weather for the last ``past_days`` days up to now."""
    locs = _get(FORECAST_API, {
        **_coords(points),
        "hourly": "precipitation,temperature_2m",
        "past_days": past_days,
        "forecast_days": 1,
        "timezone": "GMT",
    })
    return _collapse(locs)


def historical(points: list[list[float]], start: str, end: str) -> dict:
    """Archived model weather between two ISO dates, for calibration."""
    locs = _get(HISTORICAL_API, {
        **_coords(points),
        "hourly": "precipitation,temperature_2m",
        "start_date": start,
        "end_date": end,
        "timezone": "GMT",
    })
    return _collapse(locs)


def _collapse(locs: list[dict]) -> dict:
    t = [_epoch(s) for s in locs[0]["hourly"]["time"]]
    p = _mean([loc["hourly"]["precipitation"] for loc in locs])
    tc = _mean([loc["hourly"]["temperature_2m"] for loc in locs])
    # Archives lag a little behind real time: drop the not-yet-filled tail.
    n = len(p)
    while n > 0 and p[n - 1] is None:
        n -= 1
    t, p, tc = t[:n], p[:n], tc[:n]
    return {"t": t, "precip": [v if v is not None else 0.0 for v in p], "temp": _fill(tc, 3.0)}


def ensemble(points: list[list[float]], model: str, days: int) -> dict:
    """Ensemble forecast: ``precip`` and ``temp`` are lists of member series."""
    locs = _get(ENSEMBLE_API, {
        **_coords(points),
        "hourly": "precipitation,temperature_2m",
        "models": model,
        "forecast_days": days,
        "timezone": "GMT",
    })
    hourly0 = locs[0]["hourly"]
    t = [_epoch(s) for s in hourly0["time"]]
    keys_p = sorted(k for k in hourly0 if k.startswith("precipitation"))
    members_p, members_t = [], []
    for kp in keys_p:
        kt = kp.replace("precipitation", "temperature_2m")
        members_p.append(_mean([loc["hourly"][kp] for loc in locs]))
        members_t.append(_mean([loc["hourly"].get(kt, loc["hourly"]["temperature_2m"]) for loc in locs]))
    # Cut the horizon where most members run out of data instead of treating the
    # missing tail as dry, which would bias the forecast low.
    n = len(t)
    while n > 0 and sum(m[n - 1] is None for m in members_p) > len(members_p) // 2:
        n -= 1
    members_p = [[v if v is not None else 0.0 for v in m[:n]] for m in members_p]
    members_t = [_fill(m[:n], 3.0) for m in members_t]
    return {"t": t[:n], "precip": members_p, "temp": members_t}
