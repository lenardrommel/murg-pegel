"""Hourly conceptual rainfall-runoff model (HBV family) with state updating.

Per sub-catchment: degree-hour snow, a soil-moisture store that splits rain into
recharge and storage, an upper (fast) and lower (slow/baseflow) reservoir, and a
triangular routing kernel. It is deliberately small: the parameters can be
re-fitted every night from the readings collected so far, and its states can be
nudged towards each new gauge reading, which is where most short-range skill
comes from.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

LAT_RAD = math.radians(48.56)

# Prior parameters for small, steep Buntsandstein catchments of the northern
# Black Forest (fast response, low storage). Calibration starts from here and is
# pulled back towards these values when the data are thin.
DEFAULT_PARAMS: dict[str, float] = {
    "pcf": 1.15,     # precipitation correction (model grid under-catches orographic rain)
    "tt": 0.5,       # rain/snow threshold temperature [°C]
    "cfmax": 3.5,    # degree-day melt factor [mm / °C / day]
    "fc": 200.0,     # soil field capacity [mm]
    "lp": 0.7,       # fraction of fc above which ET is at its potential rate
    "beta": 2.0,     # non-linearity of recharge
    "k0": 0.06,      # quick-flow coefficient above uzl [1/h]
    "uzl": 12.0,     # threshold for quick flow [mm]
    "k1": 0.015,     # interflow coefficient [1/h]
    "perc": 0.05,    # percolation upper -> lower zone [mm/h]
    "k2": 0.0012,    # baseflow coefficient [1/h]
    "maxbas": 5.0,   # routing base length [h]
}

# Bounds for calibration (min, max). Log-scaled search for the rate constants.
BOUNDS: dict[str, tuple[float, float]] = {
    "pcf": (0.8, 1.6),
    "tt": (-1.0, 2.0),
    "cfmax": (1.5, 7.0),
    "fc": (60.0, 400.0),
    "lp": (0.4, 1.0),
    "beta": (1.0, 5.0),
    "k0": (0.01, 0.3),
    "uzl": (2.0, 40.0),
    "k1": (0.003, 0.06),
    "perc": (0.005, 0.25),
    "k2": (0.0002, 0.006),
    "maxbas": (1.0, 12.0),
}
LOG_PARAMS = {"k0", "k1", "k2", "perc", "fc", "uzl", "cfmax", "maxbas"}


def pet_mm_per_h(temp_c: float, epoch: int) -> float:
    """Oudin (2005) potential evapotranspiration, spread evenly over the day."""
    if temp_c <= -5:
        return 0.0
    doy = time.gmtime(epoch).tm_yday
    dr = 1 + 0.033 * math.cos(2 * math.pi * doy / 365)
    dec = 0.409 * math.sin(2 * math.pi * doy / 365 - 1.39)
    ws = math.acos(max(-1.0, min(1.0, -math.tan(LAT_RAD) * math.tan(dec))))
    ra = (24 * 60 / math.pi) * 0.082 * dr * (
        ws * math.sin(LAT_RAD) * math.sin(dec) + math.cos(LAT_RAD) * math.cos(dec) * math.sin(ws)
    )
    return max(0.0, ra / 2.45 * (temp_c + 5) / 100) / 24


def _kernel(maxbas: float) -> list[float]:
    n = max(1, int(math.ceil(maxbas)))
    w = [1 - abs((i + 0.5) - maxbas / 2) / (maxbas / 2) for i in range(n)]
    w = [max(x, 1e-6) for x in w]
    s = sum(w)
    return [x / s for x in w]


@dataclass
class State:
    sp: float = 0.0   # snow pack [mm]
    sm: float = 120.0  # soil moisture [mm]
    uz: float = 5.0   # upper zone [mm]
    lz: float = 25.0  # lower zone [mm]
    buf: list[float] = field(default_factory=list)  # routing buffer [mm/h]

    def copy(self) -> "State":
        return State(self.sp, self.sm, self.uz, self.lz, list(self.buf))


class Catchment:
    def __init__(self, area_km2: float, params: dict[str, float] | None = None):
        self.area = area_km2
        self.p = {**DEFAULT_PARAMS, **(params or {})}
        self.kernel = _kernel(self.p["maxbas"])
        # mm/h over the catchment -> m³/s
        self.to_q = area_km2 / 3.6

    def initial_state(self, q_m3s: float | None = None) -> State:
        """A state whose baseflow matches ``q_m3s`` (or a typical winter low flow)."""
        q_mmh = (q_m3s if q_m3s else 0.012 * self.area) / self.to_q
        st = State(sm=0.6 * self.p["fc"], uz=2.0, lz=q_mmh / self.p["k2"])
        st.buf = [q_mmh] * len(self.kernel)
        return st

    def step(self, st: State, precip: float, temp: float, epoch: int) -> float:
        """Advance one hour; returns discharge [m³/s] at the outlet."""
        p = self.p
        prec = precip * p["pcf"]
        if temp < p["tt"]:
            st.sp += prec
            inflow = 0.0
        else:
            inflow = prec
            if st.sp > 0:
                melt = min(st.sp, p["cfmax"] / 24 * (temp - p["tt"]))
                st.sp -= melt
                inflow += melt

        fc = p["fc"]
        recharge = 0.0
        if inflow > 0:
            recharge = inflow * min(1.0, (st.sm / fc) ** p["beta"])
            st.sm += inflow - recharge
        ea = pet_mm_per_h(temp, epoch) * min(1.0, st.sm / (p["lp"] * fc))
        st.sm = max(0.0, st.sm - ea)
        if st.sm > fc:
            recharge += st.sm - fc
            st.sm = fc

        st.uz += recharge
        perc = min(p["perc"], st.uz)
        st.uz -= perc
        st.lz += perc
        q0 = p["k0"] * max(0.0, st.uz - p["uzl"])
        q1 = p["k1"] * st.uz
        q = min(st.uz, q0 + q1)
        st.uz -= q
        q2 = p["k2"] * st.lz
        st.lz -= q2
        gen = q + q2

        # Triangular unit hydrograph: buf[i] is what arrives i hours from now.
        k = self.kernel
        if len(st.buf) != len(k):
            st.buf = (st.buf + [0.0] * len(k))[: len(k)]
        for i, w in enumerate(k):
            st.buf[i] += gen * w
        out = st.buf.pop(0)
        st.buf.append(0.0)
        return out * self.to_q

    @staticmethod
    def scale(st: State, ratio: float) -> None:
        """State updating: scale the runoff-producing stores by ``ratio``.

        Outlet discharge is (nearly) linear in uz, lz and the routing buffer, so
        scaling them moves the next simulated value towards the observation
        while keeping the shape of the recession.
        """
        ratio = max(0.2, min(5.0, ratio))
        st.uz *= ratio
        st.lz *= ratio
        st.buf = [b * ratio for b in st.buf]

    def run(
        self,
        st: State,
        t: list[int],
        precip: list[float],
        temp: list[float],
        obs: dict[int, float] | None = None,
        nudge: float = 0.0,
    ) -> list[float]:
        """Simulate over a series. With ``obs`` and ``nudge`` > 0 the states are
        pulled towards each available observation (partial update, 0..1)."""
        out = []
        for i, ti in enumerate(t):
            q = self.step(st, precip[i], temp[i], ti)
            if obs and nudge > 0 and ti in obs and q > 1e-6:
                r = (obs[ti] / q) ** nudge
                self.scale(st, r)
                q *= max(0.2, min(5.0, r))
            out.append(q)
        return out
