"""Apply gap-aware rate correction and cross-horizon constraints in the ablation experiments."""

from datetime import date, timedelta
import numpy as np
from pcstaf.fitting import robust_state, TAUS as FIT_CLOCKS
from pcstaf.model import H, project
from pcstaf.rate_update import finish_forecast


def physical(inc, lam, kind="full"):
    x = inc / H
    if kind == "no_physics":
        return inc.copy()
    if kind == "nonnegative_only":
        p = np.maximum(x, 0.0)
    elif kind in ["nonnegative_monotone", "nonnegative_decay"]:
        a, b = [
            np.array(v)
            for v in (
                [(1.0, 1 / 3), (0.0, 1.0)]
                if kind == "nonnegative_monotone"
                else [(1.0, 0.0), (1.0, 1.0)]
            )
        ]
        det = lambda u, v: u[0] * v[1] - u[1] * v[0]
        if det(a, x) >= 0 and det(x, b) >= 0:
            p = x.copy()
        else:
            options = [np.zeros(2)] + [
                max(0.0, float(x @ ray / (ray @ ray))) * ray for ray in [a, b]
            ]
            p = min(options, key=lambda v: float(np.sum((v - x) ** 2)))
    else:
        p = project(x)
    return (x + lam / (1 + lam) * (p - x)) * H


FIT_N, LAMBDA = 8, 1000.0  # Observation window and soft constraint weight
SHORT_N, SHORT_DAYS, HALF_SPEED = 4, 3, 0.5  # Short-interval count, duration limit and rate threshold coefficient
BLOCK_MIN, FLANK_N = 2, 2  # Minimum block size and number of adjacent points on each side
RING = tuple("DS" + str(i) for i in range(1, 20))  # Monitoring points in perimeter order
PLAN_DATE = "2026-01-26"
EPS = 1e-10
TAUS = np.asarray(FIT_CLOCKS, float)
if tuple(H) != (1.0, 3.0) or tuple(TAUS) != (1.0, 3.0, 7.0, 14.0):
    raise ValueError("Expected 1- and 3-day horizons and the 1-, 3-, 7- and 14-day scales.")
K = -TAUS[:, None] * np.expm1(-H / TAUS[:, None])
GAIN = K / K[:, [0]]
R_BAR = GAIN.mean(axis=0)
FAST = GAIN[0]
HOLD = np.array([1.0, 2.0 - np.exp(-2.0)])


def _days(a, b):
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def _prior(series, segment, left, pt, main):
    """Collect short intervals available at the forecast origin."""
    dates = sorted(d for d, (s, _) in series.items() if s == segment and d <= left)
    used = []
    old_n = 0
    for j in range(len(dates) - 1, 0, -1):
        u, v = dates[j - 1], dates[j]
        dt = _days(u, v)
        if dt <= SHORT_DAYS:
            used.append((u, v, (series[v][1] - series[u][1]) / dt))
            if j > len(dates) - (FIT_N - 1):
                old_n += 1
            if len(used) == SHORT_N:
                break
    used.reverse()
    rates = np.array([r for _, _, r in used], float)
    peak = max(0.0, float(rates.max())) if len(used) == SHORT_N else 0.0
    info = dict(
        member=pt,
        member_segment=segment,
        is_self=int(main),
        left=left,
        old_n=old_n,
        new_n=len(used),
        lag=_days(used[-1][1], left) if len(used) == SHORT_N else 0,
        old_peak=peak if old_n == SHORT_N else 0.0,
        new_peak=peak,
        extra=int(len(used) > old_n),
        complete=int(old_n < SHORT_N == len(used)),
        short_dates="|".join(u + "~" + v for u, v, _ in used),
        short_rates="|".join(str(r) for _, _, r in used),
    )
    return rates, peak, info


def _flanks(point, others, members, t):
    if point not in RING:
        raise ValueError(
            "Spatial correction requires a monitoring point on the Chengbei excavation perimeter."
        )
    n = len(RING)
    center = RING.index(point)
    block = {point}
    obs = []
    prev = (date.fromisoformat(t) - timedelta(days=1)).isoformat()
    for direction in (-1, 1):

        def neighbor(k):
            return RING[(center + direction * k) % n]

        j = 1
        while j < n and neighbor(j) in members:
            block.add(neighbor(j))
            j += 1
        flank = [neighbor(j + k) for k in range(FLANK_N)]
        if members.intersection(flank):
            continue
        seqs = [others.get(pt, {}) for pt in flank]
        if all(t in seq and prev in seq and seq[t][0] == seq[prev][0] for seq in seqs):
            obs.extend(seq[t][1] - seq[prev][1] for seq in seqs)
    return len(block), min(obs, default=0.0), max(obs, default=0.0)


def context(ds, y, own, others, point, segment, ledger, complete_through):
    """Assemble the observation history and spatial information for a forecast origin."""
    dt = np.diff(np.array(ds, dtype="datetime64[D]")).astype(float)
    rate = np.diff(y) / dt
    left, t = ds[-2:]
    g = int(dt[-1])
    short, peak, info = _prior(own, segment, left, point, True)
    moves = [float(y[-1] - y[-2])]
    peaks = [peak]
    detail = [info]
    members = {point}
    paired = reports = missing = 0
    complete = False
    if g > 1 and ledger is not None and complete_through is not None:
        delay = max(1, _days(complete_through, t))
        until = (date.fromisoformat(t) - timedelta(days=delay)).isoformat()
        reports = len({d for d in ledger if left < d <= until})
        missing = max(0, g - delay) - reports
        if missing < 0:
            raise ValueError("Invalid sequence of monitoring report dates.")
        complete = t >= PLAN_DATE and delay == 1 and reports == g - 1
        for pt, seq in sorted(others.items()):
            if left not in seq or t not in seq or seq[left][0] != seq[t][0]:
                continue
            paired += 1
            s = seq[t][0]
            if any(left < d < t and k == s for d, (k, _) in seq.items()):
                continue
            _, p, details = _prior(seq, s, left, pt, False)
            members.add(pt)
            moves.append(seq[t][1] - seq[left][1])
            peaks.append(p)
            detail.append(details)
    block, lo, hi = _flanks(point, others, members, t) if complete else (1, 0.0, 0.0)
    return (
        dict(
            gap=g,
            lag=info["lag"],
            net=moves[0],
            dt=dt,
            rate=rate,
            short=short,
            peak=peak,
            paired=paired,
            moves=np.array(moves),
            peaks=np.array(peaks),
            reports=reports,
            missing=missing,
            complete=complete,
            block=block,
            low=lo,
            high=hi,
        ),
        detail,
    )


def prepare(
    records, point, segment, origin, report_dates=None, *, complete_through=None, batch_ready=False
):
    book = {}
    if not batch_ready:
        report_dates = complete_through = None
    for row in records.itertuples():
        pt = str(row.point)
        if row.date > origin or (not batch_ready and pt != point):
            continue
        seq = book.setdefault(pt, {})
        if row.date in seq or not np.isfinite(float(row.value)):
            raise ValueError("Duplicate observation date or nonfinite displacement.")
        seq[row.date] = (int(row.segment), float(row.value))
    own = book.pop(point, {})
    obs = sorted((d, v) for d, (s, v) in own.items() if s == segment)[-FIT_N:]
    if len(obs) != FIT_N or obs[-1][0] != origin:
        raise ValueError("The current segment must contain eight observations ending at the forecast origin.")
    ds, values = zip(*obs)
    y = np.array(values, float)
    ctx, details = context(ds, y, own, book, point, segment, report_dates, complete_through)
    return ds, y, ctx, details


def fit(ds, y):
    model, _ = robust_state(ds, y, FIT_N)
    states = np.asarray([a["state"][1:] for a in model["experts"]])
    return K * states[:, [0]] + H * states[:, [1]]


def missing_share(z, moves):
    """Apply Eq. (S9) when displacements at different points have opposing signs."""
    s = z["missing"] / (z["gap"] - 1.0)
    if min(moves) < -EPS and max(moves) > EPS:
        s *= float(np.clip(moves.mean() ** 2 / np.mean(moves * moves), 0.0, 1.0))
    return s


def decompose(raw, z):
    """Separate the contributions of the target point, other monitoring points and daily observations."""
    g = z["gap"]
    b = raw.mean(axis=0)
    a = s = loc = pre_loc = e = w = mu = Q = J = T = gamma = 0.0
    held = False
    if g > 1:
        D = z["net"]
        P = z["peak"]
        v = D / g
        # The reference peak is defined for four qualifying short intervals.
        if min(D, P) > EPS:
            rates = z["short"]
            if v > EPS:
                mu = float(rates.mean())
                anchor = min(mu, rates[-1])
                if anchor > EPS:
                    a = max(0.0, 1.0 - v / (HALF_SPEED * anchor)) * np.mean(
                        raw[:, 0] < HALF_SPEED * mu - EPS
                    )
            moves = z["moves"]
            n = len(moves)
            M = float(np.median(moves))
            if n > 1 and M > EPS:
                f = np.expm1(-1.0) / np.expm1(-float(g))
                J = M / (-np.expm1(-float(g)))
                Q = min(P, M * f)
                s = missing_share(z, moves)
                if min(moves) > EPS:
                    consistency = float(
                        np.clip(moves.mean() ** 2 / np.mean(moves * moves), 0.0, 1.0)
                    )
                    pre_loc = z["reports"] / (g - 1.0) * consistency * (n - 1) / z["paired"]
                    loc = 0.0 if z["complete"] and D > P + EPS else pre_loc
                votes = np.count_nonzero((z["peaks"] > EPS) & (moves * f > z["peaks"] + EPS))
                held = bool(s > 0 and 2 * votes > n)
        # Compute the local forecast before evaluating adjacent monitoring points.
        rest = 1.0 - s - loc
        rho = rest * (1.0 - a)
        q = rest * a * mu + (loc + (0.0 if held else s)) * Q
        m = s * J if held else 0.0
        b = rho * b + q * FAST + m * HOLD
        L = z["low"]
        if (
            z["complete"]
            and z["block"] >= BLOCK_MIN
            and min(D, P) > EPS
            and L > max(v, P, b[0]) + EPS
        ):
            e = (1.0 - 1.0 / g) * L / z["high"]
            T = L
    else:
        rho, q, m = 1.0, 0.0, 0.0
        G = z["dt"][-2]
        w = (G - 1.0) / (G + 1.0)
        if w > 0.0:
            T = z["rate"][-1]
            gamma = float(np.mean((GAIN[:, 1] - R_BAR[1]) * (raw[:, 0] - b[0])))
    # Combine the corrections for monitoring resumption and routine observations.
    eta = e + w
    step = eta * (T - b[0])
    delta = b + step * R_BAR
    delta[1] -= w * gamma
    residual = (1.0 - s - loc) * (1.0 - e) if g > 1 else 0.0
    short_amp = a * mu
    # Separate the spatial contribution from the target-point contribution.
    group = (loc + (0.0 if held else s)) * Q * FAST + (s * J if held else 0.0) * HOLD
    fixed = (1 - e) * group + e * (b + (T - b[0]) * R_BAR) if g > 1 else delta.copy()
    return dict(
        old=delta,
        raw=raw.mean(0),
        fixed=fixed,
        short=short_amp,
        share=residual,
        point=a,
        site=s,
        local=loc,
        edge=e,
        once=w,
    )


def recovery(history, z):
    """Return the long-term weight, effective first-day amplitude and single-day displacement fraction."""
    D = z["net"]
    g = z["gap"]
    if g <= 1 or D <= EPS or len(z["short"]) < SHORT_N:
        return 0.0, 0.0, 0.0
    dates = history.date.to_numpy(dtype="datetime64[D]")
    steps = np.diff(dates).astype(float)
    j = np.flatnonzero(steps[:-1] <= SHORT_DAYS)[-1] + 1
    lag = float((dates[-2] - dates[j]) / np.timedelta64(1, "D"))
    if lag == 0:
        return 0.0, 0.0, 0.0
    age = steps[:-1].sum()
    y = history.value.to_numpy(float)
    strength = lag / (lag + SHORT_DAYS) * (-np.expm1(-(g - 1.0) / TAUS[-1]))
    w = strength * age / ((1.0 + strength) * age + min(g, TAUS[-1]))
    i, k = np.triu_indices(len(y), 1)
    dt = (dates[k] - dates[i]).astype(float)
    keep = dt >= TAUS[-1]
    L = (
        np.median((y[k[keep]] - y[i[keep]]) / dt[keep])
        if keep.any()
        else (y[-1] - y[0]) / (age + g)
    )
    v = min(D, max(0.0, float(L)))
    q = D / g
    S = (y[-2] - y[j]) / lag
    if v > q and S > q:
        c = (S - q) / (S + q)
        retain = np.exp(-(D / v - 1.0) / TAUS).mean()
        rate = v - c * (1.0 - retain) * (v - q)
    else:
        rate = v
    return w, rate, v / D


def forecast(
    records,
    point,
    segment,
    origin,
    report_dates=None,
    *,
    complete_through=None,
    batch_ready=False,
    fitted_rates=None,
):
    """Forecast displacement increments from the monitoring segment through the forecast origin.
    For a single monitoring point, omit the reporting calendar and concurrent observations.
    """
    x = records[records.date <= origin]
    ds, y, z, refs = prepare(
        x,
        point,
        segment,
        origin,
        report_dates,
        complete_through=complete_through,
        batch_ready=batch_ready,
    )
    state = decompose(fit(ds, y) if fitted_rates is None else fitted_rates, z)
    w = rate = p = 0.0
    if state["share"] > EPS and z["gap"] > 1:
        own = x[(x.point == point) & (x.segment == segment)].sort_values("date")
        w, rate, p = recovery(own, z)
    rho = (1.0 - w) * (1.0 - state["point"])
    amplitude = (1.0 - w) * state["short"] + w * rate
    gain = 1.0 + p * (R_BAR[1] - 1.0) if w > 0.0 else FAST[1]
    if w > 0.0:
        source = rho * state["raw"] + amplitude * np.array([1.0, gain])
        pre = state["fixed"] + state["share"] * source
    else:
        pre = state["old"]
    inc = finish_forecast(physical(pre, LAMBDA), z, state, w)
    return dict(
        origin=origin,
        increments={h: float(inc[i]) for i, h in enumerate((1, 3))},
        cumulative={h: float(y[-1] + inc[i]) for i, h in enumerate((1, 3))},
        reference=refs,
        trace=dict(
            long_weight=w * state["share"],
            active_fraction=p,
            rate=rate,
            shape=gain,
            recovery=amplitude,
            raw_weight=rho,
            pre1=float(pre[0]),
            pre3=float(pre[1]),
        ),
    )
