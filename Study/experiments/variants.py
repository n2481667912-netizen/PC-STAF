"""Evaluate each parameter perturbation at the same forecast origin."""

import numpy as np
from observations import inputs, fit, day, M
from response import physical
from pcstaf.rate_update import final_increments
from pcstaf.state_space import transition
from refit import variant

E = 1.0e-10
W = np.full(4, 0.25)
SCALE = {
    "fast": [4, 3, 2, 1],
    "slow": [1, 2, 3, 4],
    "tau1": [1, 0, 0, 0],
    "tau3": [0, 1, 0, 0],
    "tau7": [0, 0, 1, 0],
    "tau14": [0, 0, 0, 1],
}
LAM = [0, 0.01, 0.03, 0.1, 0.3, 0.5, 1, 2, 3, 5, 10, 20, 30, 50, 100, 300, 1000]
NOISE = {
    "q_half": (0.5, 1, 1),
    "q_double": (2, 1, 1),
    "r_half": (1, 0.5, 1),
    "r_double": (1, 2, 1),
    "p_half": (1, 1, 0.5),
    "p_double": (1, 1, 2),
}
SHORT = {"n3": (3, 3), "n5": (5, 3), "d2": (4, 2), "d4": (4, 4)}


def to_raw(a):
    return M.K * a[:, [4]] + M.H * a[:, [5]]


def rerun(y, par, trans, scale=(1.0, 1.0, 1.0), nobg=False):
    """Vary one noise parameter at a time, holding P0 constant when varying r."""
    a = par.copy()
    for i, (_, q, r, *_) in enumerate(par):
        x = np.array([y[0], 0.0, 0.0])
        P = scale[2] * np.diag([r, 1.0, 0.0 if nobg else 0.04])
        for obs, (F, Q) in zip(y[1:], trans[i]):
            x = F @ x
            P = F @ P @ F.T + scale[0] * q * Q
            R = scale[1] * r
            gain = P[:, 0] / (P[0, 0] + R)
            x = x + gain * (obs - x[0])
            B = np.eye(3)
            B[:, 0] -= gain
            P = B @ P @ B.T + R * np.outer(gain, gain)
        a[i, 3:] = x
    return a


def long_term(own, z, weights, n=4, d=3):
    """The threshold d determines which intervals qualify. The lag coefficient remains fixed at three days."""
    D, g = z["net"], z["gap"]
    if g <= 1 or D <= E or len(z["short"]) < n:
        return 0.0, 0.0, 0.0
    days = own.date.to_numpy(dtype="datetime64[D]")
    y = own.value.to_numpy(float)
    dt = np.diff(days).astype(float)
    j = np.flatnonzero(dt[:-1] <= d)[-1] + 1
    s = float((days[-2] - days[j]) / np.timedelta64(1, "D"))
    if s == 0:
        return 0.0, 0.0, 0.0
    H = dt[:-1].sum()
    f = s / (s + 3.0) * (-np.expm1(-(g - 1.0) / 14.0))
    wt = f * H / ((1.0 + f) * H + min(g, 14.0))
    i, k = np.triu_indices(len(y), 1)
    gap = (days[k] - days[i]).astype(float)
    keep = gap >= 14
    L = np.median((y[k[keep]] - y[i[keep]]) / gap[keep]) if keep.any() else (y[-1] - y[0]) / (H + g)
    V = min(D, max(0.0, float(L)))
    q = D / g
    S = (y[-2] - y[j]) / s
    rate = V
    if V > q and S > q:
        retain = weights @ np.exp(-(D / V - 1.0) / M.TAUS)
        rate = V - ((S - q) / (S + q)) * (1 - retain) * (V - q)
    return wt, rate, V / D


def response(raw, z, long, weights=W, half=0.5, remove="", keep_short_ratio=False):
    """Recompute the dependent weights after removing the selected model component."""
    x = weights @ raw
    R = weights @ M.GAIN
    g = z["gap"]
    if g == 1:
        G = z["dt"][-2]
        da = (G - 1.0) / (G + 1.0) if remove != "daily" else 0.0
        y = x + da * (z["rate"][-1] - x[0]) * R
        y[1] -= da * (weights @ ((M.GAIN[:, 1] - R[1]) * (raw[:, 0] - x[0])))
        return y, [0.0, 0.0, 0.0, 0.0, da, 0.0]
    D, P = z["net"], z["peak"]
    v = D / g
    a = mu = s = loc = e = Q = J = 0.0
    held = False
    if min(D, P) > E:
        rates = z["short"]
        if v > E and remove not in ("short", "own"):
            mu = float(rates.mean())
            anchor = min(mu, rates[-1])
            if anchor > E:
                a = max(0.0, 1.0 - v / (half * anchor)) * (weights @ (raw[:, 0] < half * mu - E))
        moves = z["moves"]
        n = len(moves)
        med = float(np.median(moves))
        if n > 1 and med > E and remove not in ("group", "spatial"):
            f = np.expm1(-1.0) / np.expm1(-float(g))
            J = med / (-np.expm1(-float(g)))
            Q = min(P, med * f)
            s = M.missing_share(z, moves)
            if min(moves) > E:
                consistency = float(np.clip(moves.mean() ** 2 / np.mean(moves * moves), 0.0, 1.0))
                loc = z["reports"] / (g - 1.0) * consistency * (n - 1) / z["paired"]
                if z["complete"] and D > P + E:
                    loc = 0.0
            votes = np.count_nonzero((z["peaks"] > E) & (moves * f > z["peaks"] + E))
            held = s > 0 and 2 * votes > n
    rest = 1 - s - loc
    assert rest >= -E
    # Evaluate the contribution of adjacent monitoring points after the local correction.
    rho = rest * (1.0 - a)
    hq = (loc + (0.0 if held else s)) * Q
    m = s * J if held else 0.0
    old = rho * x + (rest * a * mu + hq) * M.FAST + m * M.HOLD
    low = z["low"]
    if (
        remove not in ("edge", "spatial")
        and z["complete"]
        and z["block"] >= M.BLOCK_MIN
        and min(D, P) > E
        and low > max(v, P, old[0]) + E
    ):
        e = (1 - 1 / g) * low / z["high"]
    share = rest * (1.0 - e)
    w, rate, p = long if remove not in ("long", "own") and share > E else (0.0, 0.0, 0.0)
    if w > 0.0:
        ratio = M.FAST[1] if keep_short_ratio else 1.0 + p * (R[1] - 1.0)
        source = (1 - w) * (1 - a) * x + ((1 - w) * a * mu + w * rate) * np.array([1.0, ratio])
        group = hq * M.FAST + m * M.HOLD
        fixed = (1 - e) * group + e * (old + (low - old[0]) * R)
        pre = fixed + share * source
    else:
        pre = old + e * (low - old[0]) * R
    return pre, [a, s, loc, e, 0.0, w * share]


def finish(pair, context, weights, count=4):
    """Re-evaluate eligibility and rate weights for this variant."""
    alpha, site, local, edge, _, long_share = weights
    own = (1 - site - local) * (1 - edge)
    short_share = (own - long_share) * alpha
    return final_increments(pair, context, local, edge, short_share, count)


def job(a):
    x, own, ds, y, kw = inputs(a)
    f = fit(a)
    moref = variant(a)
    assert f["dates"] == "|".join(ds) and np.array_equal(f["values"], y)
    par = np.array(f["pars"])
    raw = to_raw(par)
    p, s, t = a["point"], a["segment"], a["origin"]
    d0, y0, z, _ = M.prepare(x, p, s, t, **kw)
    assert tuple(d0) == ds and np.array_equal(y0, y)
    trans = [[transition(float(g), float(tau)) for g in z["dt"]] for tau in M.TAUS]
    err = np.max(abs(rerun(y, par, trans) - par))
    assert err < 1e-10
    long = long_term(own, z, W)
    assert max(abs(np.array(long) - M.recovery(own, z))) < 1.0e-11
    pre, act = response(raw, z, long)
    state = M.decompose(raw, z)
    expected = np.array([state[k] for k in ("point", "site", "local", "edge", "once")])
    assert np.max(abs(np.array(act[:5]) - expected)) < 1.0e-11
    base = finish(physical(pre, M.LAMBDA), z, act)
    v = {"base": base, "M3_off": physical(raw.mean(0), 1000.0), "M3M4_off": raw.mean(0)}
    for lam in LAM:
        v["L" + str(lam)] = finish(physical(pre, lam) if lam else pre, z, act)
    for name in ["nonnegative_only", "nonnegative_monotone", "nonnegative_decay"]:
        v[name] = finish(physical(pre, 1000.0, kind=name), z, act)

    def compute(u=raw, c=z, l=long, count=4, **params):
        pair, weights = response(u, c, l, **params)
        return finish(physical(pair, 1000.0), c, weights, count)

    for key, w in SCALE.items():
        wt = np.asarray(w, float) / sum(w)
        v[key] = compute(l=long_term(own, z, wt), weights=wt)
    for key, fac in NOISE.items():
        v[key] = compute(to_raw(rerun(y, par, trans, fac)))
    for key, (n, d) in SHORT.items():
        if z["gap"] == 1:
            v[key] = base
            continue
        try:
            M.SHORT_N = n
            M.SHORT_DAYS = d
            _, _, c, _ = M.prepare(x, p, s, t, **kw)
        finally:
            M.SHORT_N = 4
            M.SHORT_DAYS = 3
        v[key] = compute(c=c, l=long_term(own, c, W, n, d), count=n)
    for name in ("short", "own", "long", "group", "edge", "spatial", "daily"):
        v["off_" + name] = compute(remove=name)
    v["fixed_ratio"] = compute(keep_short_ratio=True)
    v["half04"] = compute(half=0.4)
    v["half06"] = compute(half=0.6)
    v["no_bg_fixed"] = compute(to_raw(rerun(y, par, trans, nobg=True)))
    for key in ("window12", "windowAll", "reduced"):
        u = to_raw(np.array(moref[key])) if moref[key] is not None else raw
        v[key] = compute(u)
    v["reduced7"] = compute(u, l=long_term(own, z, np.eye(4)[2]), weights=np.eye(4)[2])
    # Compare displacement anchoring before and after the soft constraint adjustment.
    diff = float(par[:, 3].mean() - y[-1])
    v["no_anchor"] = base + diff
    v["no_anchor_old"] = finish(physical(pre + diff, 1000.0), z, act)
    assert max(abs(v["L1000"] - base)) < E and np.isfinite(np.array(list(v.values()))).all()
    meta = {
        k: a[k] for k in ("jid", "cohort", "point", "segment", "start", "origin", "gap", "kind")
    }
    full = M.forecast(x, p, s, t, **kw, fitted_rates=raw)
    assert max(abs(base[j] - full["increments"][h]) for j, h in enumerate((1, 3))) < E
    records = [
        dict(
            **meta,
            h=h,
            trial=full["increments"][h],
            level=full["cumulative"][h],
            target_date=day(t, h),
            current=y[-1],
            pre1=pre[0],
            pre3=pre[1],
            filter_diff=err,
            **dict(zip(["short_w", "site_w", "local_w", "edge_w", "daily_w", "long_w"], act)),
            **{key: float(z[i]) for key, z in v.items()},
        )
        for i, h in enumerate((1, 3))
    ]

    return records, f
