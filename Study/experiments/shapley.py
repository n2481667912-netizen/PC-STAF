"""Compute exact grouped Shapley values for two reference backgrounds."""

import numpy as np
import pandas as pd
from math import factorial
import itertools
from observations import M, inputs
from response import physical
from pcstaf.rate_update import finish_forecast
from pcstaf.state_space import transition
from variants import to_raw
from sensitivity import subsets, KEY


def dynamic(raw, history, c):
    state = M.decompose(raw, c)
    w = rate = p = 0.0
    if state["share"] > M.EPS and c["gap"] > 1:
        w, rate, p = M.recovery(history, c)
    if w > 0:
        keep = (1.0 - w) * (1.0 - state["point"])
        amplitude = (1.0 - w) * state["short"] + w * rate
        ratio = 1.0 + p * (M.R_BAR[1] - 1.0)
        pre = state["fixed"] + state["share"] * (
            keep * state["raw"] + amplitude * np.array([1.0, ratio])
        )
    else:
        pre = state["old"]
    return finish_forecast(physical(pre, M.LAMBDA), c, state, w)


def kernels(dt, pars):
    # With fixed q, r and observation dates, the Kalman recursion is linear in the measurements.
    # The identity matrix gives the increment response to each basis vector of y.
    weights = []
    for tau, q, r, *_ in pars:
        x = np.zeros((3, 8))
        x[0, 0] = 1.0
        P = np.diag([r, 1.0, 0.04])
        for i, d in enumerate(dt, 1):
            F, Q = transition(float(d), float(tau))
            x = F @ x
            P = F @ P @ F.T + q * Q
            K = P[:, 0] / (P[0, 0] + r)
            x += np.outer(K, np.eye(8)[i] - x[0])
            A = np.eye(3)
            A[:, 0] -= K
            P = A @ P @ A.T + r * np.outer(K, K)
        weights.append(-tau * np.expm1(-M.H[:, None] / tau) * x[1] + M.H[:, None] * x[2])
    return np.array(weights)


def local(pair):
    a, fitted = pair
    x, own, ds, y, kw = inputs(a)
    p, s, t, c = [a[k] for k in ("point", "segment", "origin", "cohort")]
    others = {}
    for pt, h in x.groupby("point"):
        if pt != p:
            others[pt] = {e.date: (int(e.segment), float(e.value)) for e in h.itertuples()}
    days = own.date.to_numpy(dtype="datetime64[D]")
    dates = list(own.date)
    level = own.value.to_numpy(float)
    dt = np.diff(days).astype(float)
    rate = np.diff(level) / dt
    # G5 contains earlier intervals. The seven most recent intervals form groups of 3, 2, 1 and 1.
    bits = np.array([16] * (len(rate) - 7) + [8, 8, 8, 4, 4, 2, 1])
    m = np.arange(32)[:, None] & bits
    short = rate[:-1][dt[:-1] <= 3]
    prior = float(short.mean()) if short.size else 0.0
    F = kernels(dt[-7:], np.array(fitted["pars"]))
    cerr = np.max(np.abs(F @ level[-8:] - to_raw(np.array(fitted["pars"]))))
    assert cerr < 1.0e-10
    results = []
    values = []
    for label, bg in [
        ("Zero rate", 0.0),
        ("Point-specific mean rate over earlier short intervals", prior),
    ]:
        dr = np.where(m, rate, bg) * dt
        histories = np.column_stack(
            [level[-1] - np.cumsum(dr[:, ::-1], axis=1)[:, ::-1], np.full(32, level[-1])]
        )
        histories[31] = level
        v = np.zeros((64, 2))
        for i, yy in enumerate(histories):
            y8 = yy[-8:]
            raw = F @ y8
            book = {d: (s, val) for d, val in zip(dates, yy)}
            h = own[["date", "value"]].copy() if dt[-1] > 1 else None
            if h is not None:
                h["value"] = yy
            z, _ = M.context(ds, y8, book, {}, p, s, None, None)
            v[i] = dynamic(raw, h, z)
            if c == "city" and dt[-1] > 1:
                z, _ = M.context(
                    ds, y8, book, others, p, s, kw["report_dates"], kw["complete_through"]
                )
                v[i + 32] = dynamic(raw, h, z)
            else:
                v[i + 32] = v[i]
        shap = np.zeros((6, 2))
        for j in range(6):
            for mask in range(64):
                if mask & (1 << j):
                    continue
                r = mask.bit_count()
                shap[j] += (v[mask | (1 << j)] - v[mask]) * (factorial(r) * factorial(5 - r) / 720)
        assert np.max(abs(v[-1] - v[0] - shap.sum(0))) < 1e-10
        meta = {
            k: a[k] for k in ["cohort", "jid", "kind", "point", "segment", "origin", "start", "gap"]
        }
        for i, horizon in enumerate([1, 3]):
            results.append(
                dict(
                    **meta,
                    h=horizon,
                    background=label,
                    rate_bg=bg,
                    expected=v[0, i],
                    predicted=v[-1, i],
                    kernel_error=cerr,
                    add_error=v[-1, i] - v[0, i] - shap[:, i].sum(),
                    **{f"G{k+1}": shap[k, i] for k in range(6)},
                )
            )
        values.append(v)
    return results, np.array(values)


G = ["G1", "G2", "G3", "G4", "G5", "G6"]
NAMES = [
    "Most recent observed rate",
    "Second most recent observed rate",
    "Third and fourth most recent rates",
    "Fifth to seventh most recent rates",
    "Earlier rates at the same point",
    "Spatial dependence and observation timing",
]


def summary(raw, t):
    out = []
    for bg, u in raw.groupby("background", sort=False):
        keys = ["cohort", "jid", "kind", "point", "segment", "origin", "start", "gap", "h"]
        x = t[keys + ["paired", "trial", "actual", "target_date"]].merge(u, on=keys, validate="1:1")
        assert len(x) == 1128 and abs(x.predicted - x.trial).max() < 1e-10
        for _, tag, f in subsets(x):
            for h, q in f.groupby("h"):
                vals = q[G].abs().groupby([q[r] for r in KEY]).mean()
                signed = q[G].groupby([q[r] for r in KEY]).mean()
                for scale, a in [
                    ("Equal weight per target", vals.mean()),
                    ("Equal weight per point", vals.groupby(level="point").mean().mean()),
                ]:
                    b = (
                        signed.mean()
                        if scale == "Equal weight per target"
                        else signed.groupby(level="point").mean().mean()
                    )
                    for j, g in enumerate(G):
                        out.append(
                            {
                                "Scope": tag,
                                "Horizon (days)": h,
                                "Targets": len(vals),
                                "Background": bg,
                                "Weighting": scale,
                                "Group": g,
                                "Input group": NAMES[j],
                                "Mean absolute SHAP value (mm)": a[g],
                                "Importance share (%)": 100 * a[g] / a.sum(),
                                "Mean SHAP value (mm)": b[g],
                                "Rank": int(a.rank(ascending=False, method="min")[g]),
                                "Targets with nonzero contributions": int((vals[g] > 1e-10).sum()),
                            }
                        )
    return pd.DataFrame(out)


def run(pool, jobs, fits, forecasts, scored):
    results = list(pool.map(local, zip(jobs, fits), chunksize=6))
    x = pd.DataFrame([r for row, _ in results for r in row])
    v = np.stack([mat for _, mat in results])
    assert v.shape == (780, 2, 64, 2)
    ref = pd.DataFrame(forecasts)[["jid", "h", "trial"]]
    out = x.merge(ref, on=["jid", "h"], validate="m:1")
    assert len(out) == 3120 and abs(out.trial - out.predicted).max() < 1e-10
    assert abs(out.loc[out.gap == 1, "G6"]).max() < 1e-10
    ix = [q["jid"] for q in jobs]
    # Compute the mean marginal contribution across all 720 permutations of the six groups.
    est = np.zeros((*v.shape[:2], 6, 2))
    for perm in itertools.permutations(range(6)):
        mask = 0
        for g in perm:
            new = mask + 2**g
            est[:, :, g] += v[:, :, new] - v[:, :, mask]
            mask = new
    est /= 720.0
    max_error = 0.0
    for b, bg in enumerate(["Zero rate", "Point-specific mean rate over earlier short intervals"]):
        for k, h in enumerate((1, 3)):
            a = out[(out.background == bg) & (out.h == h)].set_index("jid").loc[ix]
            e = float(
                abs(a[["G" + str(j + 1) for j in range(6)]].to_numpy() - est[:, b, :, k]).max()
            )
            diff = float(max(abs(a.trial - v[:, b, 0, k] - est[:, b, :, k].sum(axis=1))))
            assert e < 1e-10 and diff < 1e-10
            max_error = max(max_error, e, diff)
    print("Grouped SHAP, maximum permutation or reconstruction error", max_error, flush=True)
    return summary(x, scored)
