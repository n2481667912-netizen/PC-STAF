"""Estimate the reduced state-space model and compare observation windows."""

import numpy as np
from scipy.optimize import minimize
from observations import inputs, M, robust_state
from pcstaf.state_space import transition, _filter


# The reduced model sets the initial variance and process covariance terms
# of the background rate to zero. Re-estimate q and r using the same bounds and initial values.
def reduced(ds, y):
    pars = []
    gaps = np.diff(np.array(ds, dtype="datetime64[D]")).astype(float)
    for tau in M.TAUS:
        tv = [transition(float(d), float(tau)) for d in gaps]
        fun = lambda x: _filter(x, y, tv, 0.0)[0]
        bd = [(np.log(1e-6), np.log(10.0)), (np.log(0.0025), 0.0)]
        fits = []
        for k, init in enumerate([[0.001, 0.01], [0.0001, 0.0025], [0.01, 0.0025], [0.1, 0.01]]):
            opt = minimize(
                fun,
                np.log(init),
                method="L-BFGS-B",
                bounds=bd,
                options={"maxiter": 500, "maxls": 50} if k else {"maxiter": 150},
            )
            if not opt.success:
                opt = minimize(
                    fun, opt.x, method="L-BFGS-B", bounds=bd, options={"maxiter": 500, "maxls": 50}
                )
            if not opt.success:
                opt = minimize(
                    fun,
                    opt.x,
                    method="Powell",
                    bounds=bd,
                    options={"maxiter": 1000, "xtol": 1e-9, "ftol": 1e-10},
                )
            if opt.success and np.isfinite(opt.fun):
                fits.append(opt)
        assert len(fits) > 0
        theta = min(fits, key=lambda f: f.fun).x
        x = _filter(theta, y, tv, 0.0)[1]
        assert x[-1] == 0.0
        pars.append([tau, *np.exp(theta), *x])
    return pars


def variant(a):
    x, own, ds, y, kw = inputs(a)
    two = reduced(ds, y)
    res = dict(jid=a["jid"], reduced=two)
    n = len(own)
    for label, used in [("window12", min(12, n)), ("windowAll", n)]:
        if used == 8:
            res[label] = None
            continue
        if label == "windowAll" and n <= 12:
            res[label] = res["window12"]
            continue
        fitted, retry = robust_state(
            tuple(own.date.iloc[-used:]), own.value.iloc[-used:].to_numpy(float), used
        )
        res[label] = [[e["tau"], e["q"], e["r"], *e["state"]] for e in fitted["experts"]]
        res[label + "_retried"] = bool(retry)
    return res
