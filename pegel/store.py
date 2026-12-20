"""Plain-file storage for readings and small JSON state (lives on the data branch)."""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path


class Store:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "obs").mkdir(parents=True, exist_ok=True)

    # --- readings -------------------------------------------------------
    def _obs_file(self, year: int) -> Path:
        return self.root / "obs" / f"{year}.csv"

    def append_readings(self, rows: list[tuple[int, str, float | None, float | None]]) -> int:
        """Append (epoch, station, w_cm, q_m3s) rows not stored yet. Returns count added."""
        added = 0
        by_year: dict[int, list] = {}
        for r in rows:
            by_year.setdefault(time.gmtime(r[0]).tm_year, []).append(r)
        for year, items in by_year.items():
            path = self._obs_file(year)
            seen = {(t, s) for t, s, _, _ in self._read_file(path)}
            new = [r for r in sorted(items) if (r[0], r[1]) not in seen]
            if not new:
                continue
            exists = path.exists()
            with path.open("a", newline="") as f:
                w = csv.writer(f)
                if not exists:
                    w.writerow(["epoch", "station", "w_cm", "q_m3s"])
                for t, s, wv, qv in new:
                    w.writerow([t, s, "" if wv is None else wv, "" if qv is None else qv])
            added += len(new)
        return added

    @staticmethod
    def _read_file(path: Path) -> list[tuple[int, str, float | None, float | None]]:
        if not path.exists():
            return []
        out = []
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                out.append((
                    int(row["epoch"]),
                    row["station"],
                    float(row["w_cm"]) if row["w_cm"] else None,
                    float(row["q_m3s"]) if row["q_m3s"] else None,
                ))
        return out

    def readings(self, since: int) -> list[tuple[int, str, float | None, float | None]]:
        y0, y1 = time.gmtime(since).tm_year, time.gmtime().tm_year
        rows = []
        for y in range(y0, y1 + 1):
            rows += [r for r in self._read_file(self._obs_file(y)) if r[0] >= since]
        return sorted(rows)

    def q_series(self, station: str, since: int) -> dict[int, float]:
        return {t: q for t, s, _, q in self.readings(since) if s == station and q is not None}

    # --- json -----------------------------------------------------------
    def load(self, name: str, default):
        path = self.root / name
        if not path.exists():
            return default
        return json.loads(path.read_text())

    def save(self, name: str, data, compact: bool = False) -> None:
        path = self.root / name
        tmp = path.with_suffix(".tmp")
        if compact:
            tmp.write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False))
        else:
            tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
        os.replace(tmp, path)


def hourly(obs: dict[int, float], tolerance: int = 20 * 60) -> dict[int, float]:
    """Map readings onto full hours (nearest reading within ``tolerance`` seconds)."""
    out: dict[int, tuple[int, float]] = {}
    for t, q in obs.items():
        h = (t + 1800) // 3600 * 3600
        d = abs(t - h)
        if d <= tolerance and (h not in out or d < out[h][0]):
            out[h] = (d, q)
    return {h: v for h, (_, v) in out.items()}
