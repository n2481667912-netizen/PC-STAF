from __future__ import annotations
import numpy as np
from scipy.optimize import minimize


def transition(days: float, tau: float):
    a = np.exp(-days / tau)
    b = -np.expm1(-days / tau)
    f = np.array([[1.0, tau * b, days], [0.0, a, 0.0], [0.0, 0.0, 1.0]])
    q = np.zeros((3, 3))
    q[0, 0] = tau * tau * days - 2 * tau**3 * b + tau**3 * (1 - a * a) / 2
    q[0, 1] = q[1, 0] = tau * tau * b * b / 2
    q[1, 1] = tau * (1 - a * a) / 2
    return (f, q)


def _filter(theta, values, transitions, background_variance):
    q, r = np.exp(theta)
    x = np.array([values[0], 0.0, 0.0])
    p = np.diag([r, 1.0, background_variance])
    loss = 0.0
    for value, (f, qq) in zip(values[1:], transitions):
        x = f @ x
        p = f @ p @ f.T + q * qq
        innovation = value - x[0]
        variance = p[0, 0] + r
        loss += 0.5 * (np.log(2 * np.pi * variance) + innovation**2 / variance)
        k = p[:, 0] / variance
        x = x + k * innovation
        a = np.eye(3)
        a[:, 0] -= k
        p = a @ p @ a.T + r * np.outer(k, k)
    return (float(loss), x, p)


def predict(
    dates,
    values,
    horizons=(1, 3),
    *,
    window=8,
    taus=(1.0, 3.0, 7.0, 14.0),
    background_variance=0.04,
    observation_variance_floor=0.0025,
    multistart=True,
):
    t = np.asarray(dates, dtype="datetime64[D]")
    y = np.asarray(values, dtype=float)
    if t.ndim != 1 or y.ndim != 1 or len(t) != len(y):
        raise ValueError("Dates and displacement measurements must be one-dimensional arrays of equal length.")
    if len(y) < 8:
        raise ValueError(
            "State estimation requires at least eight observed displacements."
        )
    if (
        np.isnat(t).any()
        or not np.isfinite(y).all()
        or np.any(np.diff(t) <= np.timedelta64(0, "D"))
    ):
        raise ValueError(
            "Measurements must be finite and observation dates must be strictly increasing."
        )
    if (
        window < 4
        or background_variance <= 0
        or (not 0 < observation_variance_floor <= 1)
    ):
        raise ValueError("Invalid state estimation window or variance parameter.")
    if not taus or any((tau <= 0 for tau in taus)) or any((h <= 0 for h in horizons)):
        raise ValueError("Decay timescales and forecast horizons must be positive.")
    input_n = len(y)
    t = t[-window:]
    y = y[-window:]
    gaps = np.diff(t).astype(float)
    experts = []
    for tau in taus:
        trans = [transition(float(dt), float(tau)) for dt in gaps]
        fun = lambda theta: _filter(theta, y, trans, background_variance)[0]
        bounds = [
            (np.log(1e-06), np.log(10.0)),
            (np.log(observation_variance_floor), np.log(1.0)),
        ]
        opt = minimize(
            fun,
            np.log([0.001, 0.01]),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 150},
        )
        if not opt.success:
            opt = minimize(
                fun,
                opt.x,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 500, "maxls": 50},
            )
        if not opt.success:
            raise RuntimeError(f"Likelihood fit failed: {opt.message}")
        if multistart:
            candidates = [opt]
            for initial in [[0.0001, 0.0025], [0.01, 0.0025], [0.1, 0.01]]:
                extra = minimize(
                    fun,
                    np.log(initial),
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 500, "maxls": 50},
                )
                if not extra.success:
                    raise RuntimeError(
                        f"Additional likelihood fit failed: {extra.message}"
                    )
                candidates.append(extra)
            opt = min(candidates, key=lambda fit: fit.fun)
        loss, x, p = _filter(opt.x, y, trans, background_variance)
        inc = {h: float(-tau * np.expm1(-h / tau) * x[1] + h * x[2]) for h in horizons}
        experts.append(
            dict(
                tau=float(tau),
                q=float(np.exp(opt.x[0])),
                r=float(np.exp(opt.x[1])),
                state=x.tolist(),
                increments=inc,
                loss=loss,
            )
        )
    increments = {
        h: float(np.mean([v["increments"][h] for v in experts])) for h in horizons
    }
    return dict(
        origin=str(t[-1]),
        current=float(y[-1]),
        input_n=input_n,
        used_n=len(y),
        history_start=str(t[0]),
        increments=increments,
        cumulative={h: float(y[-1] + v) for h, v in increments.items()},
        experts=experts,
    )
