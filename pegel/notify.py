"""Push notifications via ntfy (https://ntfy.sh): free apps for iOS, Android, desktop.

Set the repository secret NTFY_TOPIC to a long random topic name and subscribe to
it in the ntfy app. Without the secret, messages are only printed.
"""

from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

BERLIN = ZoneInfo("Europe/Berlin")


def level_index(levels: list[dict], q: float) -> int:
    idx = 0
    for i, lvl in enumerate(levels):
        if q >= lvl["min"]:
            idx = i
    return idx


def level_with_hysteresis(levels: list[dict], q: float, prev: int | None, hyst: float) -> int:
    """Move up as soon as a threshold is reached, move down only ``hyst`` below it,
    so a river hovering at 10 m³/s does not ping every 15 minutes."""
    raw = level_index(levels, q)
    if prev is None or raw >= prev:
        return raw
    idx = prev
    while idx > 0 and q < levels[idx]["min"] - hyst:
        idx -= 1
    return idx


def fmt_time(epoch: int) -> str:
    d = datetime.fromtimestamp(epoch, BERLIN)
    days = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]
    return f"{days[d.weekday()]} {d:%H:%M}"


def send(title: str, message: str, tags: list[str], priority: int = 3) -> None:
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    print(f"[notify] {title}: {message}")
    if not topic:
        return
    server = os.environ.get("NTFY_SERVER", "https://ntfy.sh").rstrip("/")
    body = {"topic": topic, "title": title, "message": message, "tags": tags, "priority": priority}
    page = os.environ.get("PAGE_URL")
    if page:
        body["click"] = page
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("NTFY_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(server, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            resp.read()
    except Exception as e:  # a failed push must not break data collection
        print(f"[notify] sending failed: {e}")


def check(cfg: dict, state: dict, q_now: float | None, t_now: int, fc: dict | None) -> dict:
    levels = cfg["levels"]
    ncfg = cfg["notify"]
    river = cfg["river"]

    if q_now is not None:
        prev = state.get("level")
        idx = level_with_hysteresis(levels, q_now, prev, ncfg["hysteresis_m3s"])
        if prev is not None and idx != prev:
            lvl = levels[idx]
            up = idx > prev
            arrow = "steigt" if up else "fällt"
            title = f"{river}: {lvl['label']}"
            msg = f"{q_now:.1f} m³/s ({arrow}, {fmt_time(t_now)})."
            if idx == 0:
                msg += " Nicht mehr fahrbar."
            tags = ["ocean"] if up else ["chart_with_downwards_trend"]
            if lvl["key"] in ("hoch", "hochwasser"):
                tags = ["warning"]
            send(title, msg, tags, priority=4 if up and idx >= 1 else 3)
        state["level"] = idx

    # Heads-up from the forecast before the river actually comes up.
    if fc and q_now is not None:
        key = ncfg["forecast_threshold_key"]
        thr = next(lvl for lvl in levels if lvl["key"] == key)
        horizon = t_now + ncfg["forecast_horizon_h"] * 3600
        probs = [(t, p) for t, p in zip(fc["t"], fc["exceed"].get(key, [])) if t <= horizon]
        hit = next(((t, p) for t, p in probs if p >= ncfg["forecast_min_probability"]), None)
        last = state.get("forecast_alert", 0)
        cool = ncfg["forecast_cooldown_h"] * 3600
        if q_now < thr["min"] and hit and t_now - last > cool:
            t_hit, _ = hit
            p_max = max(p for _, p in probs)
            peak = max(fc["p50"][: len(probs)]) if probs else 0
            send(
                f"{river}: bald fahrbar?",
                f"Vorhersage: ab ca. {fmt_time(t_hit)} über {thr['min']:g} m³/s "
                f"(Wahrscheinlichkeit bis {p_max:.0%}, Median-Spitze {peak:.0f} m³/s). "
                f"Aktuell {q_now:.1f} m³/s.",
                ["crystal_ball"],
            )
            state["forecast_alert"] = t_now
    return state
