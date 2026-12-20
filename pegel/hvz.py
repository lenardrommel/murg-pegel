"""Current gauge readings from the Hochwasservorhersagezentrale Baden-Württemberg.

HVZ publishes no time-series API. Its gauge page loads ``hvz_peg_stmn.js``, a
JavaScript array with one row per gauge holding the latest water level (W) and
discharge (Q). It is refreshed every ~15 minutes, so polling it on that cadence
builds the history ourselves.
"""

from __future__ import annotations

import re
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

# Column positions, from HVZ's own hvz_peg_var.js.
POS_ID, POS_NAME, POS_RIVER = 0, 1, 2
POS_W, POS_W_UNIT, POS_W_TIME = 4, 5, 6
POS_Q, POS_Q_UNIT, POS_Q_TIME = 7, 8, 9
POS_FLAG = 10
POS_AREA = 25
POS_MQ = 41
POS_MNQ = 44

_TOKEN = re.compile(r"'((?:[^'\\]|\\.)*)'|(-?\d+(?:\.\d+)?)")
_TIME = re.compile(r"(\d{2})\.(\d{2})\.(\d{4}) (\d{2}):(\d{2}) (MEZ|MESZ|CET|CEST)")
_OFFSET = {"MEZ": 1, "CET": 1, "MESZ": 2, "CEST": 2}


@dataclass
class Reading:
    station_id: str
    name: str
    river: str
    w_cm: float | None
    w_time: datetime | None
    q_m3s: float | None
    q_time: datetime | None
    stale: bool
    area_km2: float | None
    mq: float | None
    mnq: float | None


def parse_time(text: str) -> datetime | None:
    m = _TIME.search(text or "")
    if not m:
        return None
    d, mo, y, h, mi, zone = m.groups()
    local = datetime(int(y), int(mo), int(d), int(h), int(mi))
    return (local - timedelta(hours=_OFFSET[zone])).replace(tzinfo=timezone.utc)


def _num(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def parse(js: str) -> dict[str, Reading]:
    out: dict[str, Reading] = {}
    for line in js.splitlines():
        line = line.strip()
        if not line.startswith("['"):
            continue
        row = [s if s or n == "" else n for s, n in _TOKEN.findall(line)]
        if len(row) <= POS_MNQ:
            continue
        sid = row[POS_ID]
        out[sid] = Reading(
            station_id=sid,
            name=row[POS_NAME],
            river=row[POS_RIVER],
            w_cm=_num(row[POS_W]),
            w_time=parse_time(row[POS_W_TIME]),
            q_m3s=_num(row[POS_Q]),
            q_time=parse_time(row[POS_Q_TIME]),
            # Flag 3 is "Wert > Zeitlimit": the gauge has not reported recently.
            stale=str(row[POS_FLAG]) not in ("0", ""),
            area_km2=_num(row[POS_AREA]),
            mq=_num(row[POS_MQ]),
            mnq=_num(row[POS_MNQ]),
        )
    return out


def fetch(url: str, timeout: float = 30) -> dict[str, Reading]:
    req = urllib.request.Request(url, headers={"User-Agent": "murg-pegel/1.0 (+github actions)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return parse(raw.decode("utf-8", errors="replace"))
