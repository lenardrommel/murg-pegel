"""Gaussian-process error model on top of the HBV ensemble forecast.

The HBV model gets the physics roughly right but has systematic errors that
depend on the situation: it may rise too fast after heavy rain on dry soil,
recede too slowly, or mis-handle rain on snow. A GP learns these errors from
the forecasts we issue and the readings that follow.

Target   y = log(Q_obs + c) - log(Q_hbv_p50 + c)  at the valid time,
         i.e. the multiplicative error of the raw HBV median.
Inputs   x = situation at issue time and lead time (see ``FEATURES``).
Prior    zero mean, ARD squared-exponential kernel + white noise.

The zero prior mean matters: far from anything seen in training the
correction falls back to "no correction", so the layer can only help where it
has evidence. The posterior variance of the latent error (not the noise) is
added to the ensemble spread, so the bands widen where the GP is unsure of its
own correction.

Training (nightly) splits the record in time, fits hyperparameters on the
earlier 80 % by maximising the marginal likelihood, and adopts the model only if
it beats the raw HBV median on the later 20 %.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve

C = 0.5  # m³/s offset inside the logs; keeps low flows from dominating
LEADS_H = [1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 24, 30, 36, 42, 48, 60, 72, 96, 120]
FEATURES = [
    "log_lead",      # log(1 + lead h)
    "log_q0",        # log(Q now + c)
    "trend_rel",     # observed change over the last 3 h, relative to Q now [1/h]
    "innovation",    # log(Q now / HBV open-loop guess for now): how wrong the model was
    "pred_change",   # log(HBV p50 at lead / Q now): what HBV expects to happen
    "spread",        # log(p90 / p10) at lead: weather uncertainty
    "log_p_window",  # log(1 + forecast catchment rain from now to lead) [mm]
    "log_p_recent",  # log(1 + rain in the 6 h before the valid time) [mm]
    "temp",          # mean catchment temperature up to the valid time [°C]
]
MAX_TRAIN = 800
MIN_PAIRS = 200
Z80 = 1.2816  # standard-normal 90 % quantile: the 80 % band is ±Z80·σ
Z = np.array([-1.4652, -0.7916, -0.3661, 0.0, 0.3661, 0.7916, 1.4652])  # normal quantiles at (k+0.5)/7


# --- features --------------------------------------------------------------
def features(fc: dict, i: int, q0: float, trend: float | None, now_h: int) -> list[float]:
    t = fc["t"][i]
    lead = (t - now_h) / 3600
    p50, p10, p90 = fc["p50"][i], fc["p10"][i], fc["p90"][i]
    rain_win = sum(fc["_precip_p50"][: i + 1])
    rain_recent = 0.0
    for h in range(6):
        th = t - h * 3600
        if th > now_h:
            j = i - h
            rain_recent += fc["_precip_p50"][j] if j >= 0 else 0.0
        else:
            rain_recent += fc["_precip_past"].get(th, 0.0)
    temps = fc["_temp_p50"][max(0, i - 23): i + 1]
    tr = 0.0 if trend is None else max(-0.5, min(0.5, trend / (q0 + C)))
    innov = math.log((q0 + C) / (fc["_open_loop_now"] + C))
    return [
        math.log1p(lead),
        math.log(q0 + C),
        tr,
        max(-2.0, min(2.0, innov)),
        math.log((p50 + C) / (q0 + C)),
        math.log((p90 + C) / (p10 + C)),
        math.log1p(rain_win),
        math.log1p(rain_recent),
        sum(temps) / len(temps),
    ]


def log_entry(fc: dict, q0: float, trend: float | None, now_h: int) -> dict:
    """What to remember about an issued forecast so it can train the GP later."""
    idx = {t: i for i, t in enumerate(fc["t"])}
    leads = {}
    for lead in LEADS_H:
        i = idx.get(now_h + lead * 3600)
        if i is None:
            continue
        leads[str(lead)] = {
            "x": [round(v, 4) for v in features(fc, i, q0, trend, now_h)],
            "p50": round(fc["p50"][i], 3),
        }
    return {"t0": now_h, "q0": round(q0, 3), "leads": leads}


# --- the GP ------------------------------------------------------------------
class GP:
    """Exact GP regression, ARD squared-exponential kernel, Gaussian noise.

    Hyperparameters θ = [log ℓ_1..ℓ_d, log σ_f, log σ_n] on standardised inputs.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray):
        self.X, self.y, self.theta = X, y, theta
        d = X.shape[1]
        ls, sf2, sn2 = np.exp(theta[:d]), math.exp(2 * theta[d]), math.exp(2 * theta[d + 1])
        K = self._k(X, X, ls, sf2) + (sn2 + 1e-8) * np.eye(len(X))
        self._cho = cho_factor(K, lower=True)
        self._alpha = cho_solve(self._cho, y)
        self._ls, self._sf2 = ls, sf2

    @staticmethod
    def _k(A: np.ndarray, B: np.ndarray, ls: np.ndarray, sf2: float) -> np.ndarray:
        a, b = A / ls, B / ls
        d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
        return sf2 * np.exp(-0.5 * np.maximum(d2, 0.0))

    def predict(self, Xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and variance of the latent error (noise excluded)."""
        Ks = self._k(Xs, self.X, self._ls, self._sf2)
        mu = Ks @ self._alpha
        v = cho_solve(self._cho, Ks.T)
        var = np.maximum(self._sf2 - (Ks * v.T).sum(1), 1e-10)
        return mu, var

    # Hyperparameter fitting -------------------------------------------------
    @staticmethod
    def nlml(theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        """Negative log marginal likelihood + weak log-normal hyperpriors, with gradient."""
        n, d = X.shape
        ls, sf2, sn2 = np.exp(theta[:d]), math.exp(2 * theta[d]), math.exp(2 * theta[d + 1])
        diff2 = (X[:, None, :] - X[None, :, :]) ** 2 / ls**2  # n×n×d
        kse = sf2 * np.exp(-0.5 * diff2.sum(-1))
        K = kse + (sn2 + 1e-8) * np.eye(n)
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(theta)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
        val = 0.5 * y @ alpha + np.log(np.diag(L)).sum() + 0.5 * n * math.log(2 * math.pi)
        Kinv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(n)))
        W = Kinv - np.outer(alpha, alpha)  # d nlml / dK = 0.5 W
        grad = np.empty_like(theta)
        for j in range(d):
            grad[j] = 0.5 * (W * kse * diff2[:, :, j]).sum()
        grad[d] = 0.5 * (W * 2 * kse).sum()
        grad[d + 1] = 0.5 * np.trace(W) * 2 * sn2
        # Hyperpriors: lengthscales ~ logN(log 1.5, 1), σ_f ~ logN(log 0.2, 1), σ_n ~ logN(log 0.1, 1)
        mu_p = np.r_[np.full(d, math.log(1.5)), math.log(0.2), math.log(0.1)]
        val += 0.5 * ((theta - mu_p) ** 2).sum()
        grad += theta - mu_p
        return float(val), grad

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, restarts: int = 3, seed: int = 0, theta0=None) -> "GP":
        rng = np.random.default_rng(seed)
        d = X.shape[1]
        bounds = [(math.log(0.05), math.log(50.0))] * d + [(math.log(0.01), math.log(3.0)), (math.log(0.02), math.log(2.0))]
        base = np.r_[np.full(d, math.log(1.5)), math.log(max(np.std(y), 0.02)), math.log(0.1)]
        starts = [base if theta0 is None else np.asarray(theta0)]
        starts += [base + rng.normal(0, 0.7, size=base.shape) for _ in range(restarts - 1)]
        best = None
        for s in starts:
            s = np.clip(s, [b[0] for b in bounds], [b[1] for b in bounds])
            res = minimize(cls.nlml, s, args=(X, y), jac=True, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 200})
            if best is None or res.fun < best.fun:
                best = res
        assert best is not None
        return cls(X, y, best.x)


# --- training data ------------------------------------------------------------
def pairs(log: list[dict], obs_at) -> list[tuple[int, int, list[float], float, float, float]]:
    """(t0, lead, x, y, hbv_p50, obs) for every logged forecast whose valid time has a reading."""
    out = []
    for e in log:
        for lead, d in e["leads"].items():
            obs = obs_at(e["t0"] + int(lead) * 3600)
            if obs is None:
                continue
            y = math.log(obs + C) - math.log(d["p50"] + C)
            out.append((e["t0"], int(lead), d["x"], y, d["p50"], obs))
    return out


def train(log: list[dict], obs_at, seed: int = 0) -> dict:
    data = pairs(log, obs_at)
    info: dict = {"trained": int(time.time()), "pairs": len(data), "active": False}
    if len(data) < MIN_PAIRS:
        info["reason"] = f"zu wenige Paare ({len(data)} < {MIN_PAIRS})"
        return info

    data.sort(key=lambda r: r[0])
    t0s = sorted({r[0] for r in data})
    split = t0s[int(0.8 * len(t0s))]
    # No leakage: training targets must lie before the validation period starts.
    tr = [r for r in data if r[0] + r[1] * 3600 < split]
    va = [r for r in data if r[0] >= split]
    if len(tr) < MIN_PAIRS // 2 or len(va) < 50:
        info["reason"] = f"Split zu klein (train {len(tr)}, val {len(va)})"
        return info

    rng = np.random.default_rng(seed)

    def arrays(rows, cap):
        if len(rows) > cap:
            rows = [rows[i] for i in sorted(rng.choice(len(rows), cap, replace=False))]
        X = np.array([r[2] for r in rows], float)
        y = np.array([r[3] for r in rows], float)
        return rows, X, y

    _, Xtr, ytr = arrays(tr, MAX_TRAIN)
    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-6
    gp = GP.fit((Xtr - mean) / std, ytr, seed=seed)

    Xva = np.array([r[2] for r in va], float)
    mu, var = gp.predict((Xva - mean) / std)
    raw = np.array([r[4] for r in va])
    obs = np.array([r[5] for r in va])
    lead = np.array([r[1] for r in va])
    # Ensemble spread in log space, back from the logged p90/p10 ratio.
    sd_ens = Xva[:, FEATURES.index("spread")] / (2 * Z80)
    corr = np.exp(np.log(raw + C) + mu) - C

    # Per lead: use the correction only where it helps, then find the extra
    # log-space spread that makes the 80 % band cover ~80 % of readings.
    lead_weight, extra_sd, by_lead = {}, {}, {}
    for L in sorted(set(lead.tolist())):
        m = lead == L
        mae_h = float(np.abs(raw[m] - obs[m]).mean())
        mae_g = float(np.abs(corr[m] - obs[m]).mean())
        w = 1.0 if mae_g < mae_h else 0.0
        resid = np.abs(np.log(obs[m] + C) - np.log(raw[m] + C) - w * mu[m])
        base_var = sd_ens[m] ** 2 + w * w * var[m]
        extra = 0.0
        for e in np.arange(0.0, 1.5, 0.005):
            if (resid <= Z80 * np.sqrt(base_var + e * e)).mean() >= 0.8:
                extra = float(e)
                break
        else:
            extra = 1.5
        lead_weight[str(L)], extra_sd[str(L)] = w, round(extra, 3)
        by_lead[str(L)] = {"n": int(m.sum()), "mae_hbv": round(mae_h, 3), "mae_gp": round(mae_g, 3),
                           "used": bool(w), "extra_sd": round(extra, 3)}
    w_arr = np.array([lead_weight[str(L)] for L in lead.tolist()])
    corr_w = np.exp(np.log(raw + C) + w_arr * mu) - C
    mae_raw = float(np.abs(raw - obs).mean())
    mae_gp = float(np.abs(corr_w - obs).mean())
    info["validation"] = {
        "n_train": len(ytr), "n_val": len(va),
        "mae_hbv": round(mae_raw, 3), "mae_gp": round(mae_gp, 3), "by_lead": by_lead,
    }
    info["lead_weight"] = lead_weight
    info["extra_sd"] = extra_sd
    if mae_gp > 0.97 * mae_raw:
        info["reason"] = "GP nicht besser als HBV auf dem Validierungszeitraum"
        return info

    # Adopted: refit on everything, warm-started from the validated hyperparameters.
    _, Xall, yall = arrays(data, MAX_TRAIN)
    mean, std = Xall.mean(0), Xall.std(0) + 1e-6
    gp = GP.fit((Xall - mean) / std, yall, restarts=1, theta0=gp.theta, seed=seed)
    d = Xall.shape[1]
    info.update({
        "active": True,
        "features": FEATURES,
        "x_mean": mean.round(5).tolist(),
        "x_std": std.round(5).tolist(),
        "theta": gp.theta.round(5).tolist(),
        "lengthscales": dict(zip(FEATURES, np.exp(gp.theta[:d]).round(3).tolist())),
        "X": ((Xall - mean) / std).round(4).tolist(),
        "y": yall.round(4).tolist(),
    })
    return info


# --- applying it ----------------------------------------------------------------
def load(info: dict) -> tuple[GP, np.ndarray, np.ndarray] | None:
    if not info.get("active") or info.get("features") != FEATURES:
        return None
    gp = GP(np.array(info["X"]), np.array(info["y"]), np.array(info["theta"]))
    return gp, np.array(info["x_mean"]), np.array(info["x_std"])


def _interp(table: dict[str, float], lead_h: np.ndarray) -> np.ndarray:
    xs = np.array(sorted(int(k) for k in table), float)
    ys = np.array([table[str(int(k))] for k in xs], float)
    return np.interp(lead_h, xs, ys)  # flat beyond the ends


def apply(model, info: dict, fc: dict, q0: float, trend: float | None, now_h: int) -> tuple[list[list[float]], list[float]]:
    """Corrected samples: every ensemble member shifted by the (lead-gated) GP mean
    and jittered with the GP's own uncertainty plus the calibrated extra spread
    (7 fixed normal quantiles per member)."""
    gp, mean, std = model
    X = np.array([features(fc, i, q0, trend, now_h) for i in range(len(fc["t"]))])
    mu, var = gp.predict((X - mean) / std)
    lead_h = (np.array(fc["t"]) - now_h) / 3600
    w = _interp(info["lead_weight"], lead_h)
    extra = _interp(info["extra_sd"], lead_h)
    mu = w * mu
    sd = np.sqrt(w * w * var + extra * extra)
    total = np.asarray(fc["_total"])  # members × hours
    logq = np.log(total + C)[:, None, :] + mu[None, None, :] + sd[None, None, :] * Z[None, :, None]
    samples = (np.exp(logq) - C).reshape(-1, total.shape[1])
    return samples.clip(min=0).tolist(), mu.tolist()
