import numpy as np
from scipy.optimize import minimize
from .state_space import predict as state_predict, transition, _filter

TAUS = (1.0, 3.0, 7.0, 14.0)


def robust_state(dates, values, used):
    try:
        return (state_predict(dates, values, window=used, taus=TAUS), False)
    except RuntimeError as error:
        y = np.asarray(values)[-used:]
        dt = np.diff(np.asarray(dates, dtype="datetime64[D]")[-used:]).astype(float)
        experts = []
        optimizer_log = []
        for tau in TAUS:
            transitions = [transition(float(d), float(tau)) for d in dt]
            objective = lambda theta: _filter(theta, y, transitions, 0.04)[0]
            bounds = [(np.log(1e-06), np.log(10.0)), (np.log(0.0025), 0.0)]
            candidates = []
            for initial in (
                [0.001, 0.01],
                [0.0001, 0.0025],
                [0.01, 0.0025],
                [0.1, 0.01],
            ):
                fit = minimize(
                    objective,
                    np.log(initial),
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 500, "maxls": 50},
                )
                solver = "L-BFGS-B"
                if not fit.success:
                    fit = minimize(
                        objective,
                        fit.x,
                        method="Powell",
                        bounds=bounds,
                        options={"maxiter": 1000, "xtol": 1e-09, "ftol": 1e-10},
                    )
                    solver = "Powell"
                optimizer_log.append(
                    dict(
                        tau=tau,
                        initial=initial,
                        success=bool(fit.success),
                        solver=solver,
                        loss=float(fit.fun),
                    )
                )
                if fit.success and np.isfinite(fit.fun):
                    candidates.append(fit)
            if not candidates:
                raise RuntimeError(f"No converged fit, tau={tau}")
            fit = min(candidates, key=lambda f: f.fun)
            loss, state, _ = _filter(fit.x, y, transitions, 0.04)
            experts.append(
                dict(
                    tau=tau,
                    state=state.tolist(),
                    q=float(np.exp(fit.x[0])),
                    r=float(np.exp(fit.x[1])),
                    loss=loss,
                    increments={
                        str(h): float(
                            -tau * np.expm1(-h / tau) * state[1] + h * state[2]
                        )
                        for h in (1, 3)
                    },
                )
            )
        return (
            dict(
                experts=experts, optimizer_log=optimizer_log, initial_error=str(error)
            ),
            True,
        )
