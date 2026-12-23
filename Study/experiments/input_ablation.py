"""Refit the model after removing each of the six input groups."""

from decimal import Decimal
import math, statistics
import numpy as np
import pandas as pd
from observations import M, db as observations_db, dates, day


def issue(a):
    p, seg, t, left = a["point"], a["segment"], a["origin"], a["start"]
    db, calendar = observations_db(), dates()
    x = db[db.date <= t].copy()
    ix = x.index[(x.point == p) & (x.segment == seg)]
    ds = x.loc[ix, "date"].tolist()
    assert ds[-2:] == [left, t] and "|".join(ds[-8:]) == a["dates"]
    assert max(x.date) == t and len(ds) >= 8 and t >= "2026-03-20"
    # At fixed observation dates, a zero rate corresponds to a zero displacement increment.
    # Decimal arithmetic preserves the increments outside the selected input group.
    values = [Decimal(str(v)) for v in x.loc[ix, "value"].tolist()]
    diff = [v - u for u, v in zip(values, values[1:])]
    groups = [5] * (len(diff) - 7) + [4, 4, 4, 3, 3, 2, 1]
    kw = dict(
        report_dates=[d for d in calendar if d < t], complete_through=day(t, -1), batch_ready=True
    )
    out = [
        {
            **{k: a[k] for k in ("jid", "point", "segment", "origin", "start", "gap")},
            "h": h,
            "target_date": day(t, h),
            "current": float(values[-1]),
        }
        for h in (1, 3)
    ]
    # Cache state estimates by observation dates and displacements within each forecast origin.
    native = M.fit
    cache = {}

    def fit(d, y):
        k = (tuple(d), tuple(y))
        if k not in cache:
            cache[k] = native(d, y)
        return cache[k].copy()

    for g in range(7):
        col = "full" if g == 0 else "G" + str(g)
        z = x.copy()
        if 1 <= g <= 5:
            new = [values[-1]]
            for inc, tag in zip(diff[::-1], groups[::-1]):
                new.append(new[-1] - (inc if tag != g else Decimal("0")))
            new.reverse()
            assert new[-1] == values[-1] and len(new) == len(values)
            assert all(
                (v - u) == (dd if tag != g else 0)
                for u, v, dd, tag in zip(new, new[1:], diff, groups)
            )
            z.loc[ix, "value"] = [float(v) for v in new]
            if g == 5:
                assert new[-8:] == values[-8:]
        if g == 6:
            z = z.loc[ix].copy()
        rates = fit(ds[-8:], z.loc[ix, "value"].to_numpy(float)[-8:])
        y = M.forecast(z, p, seg, t, fitted_rates=rates, **(kw if g != 6 else {}))
        for r in out:
            h = r["h"]
            v = y["increments"][h]
            assert np.isfinite(v) and abs(y["cumulative"][h] - float(values[-1]) - v) < 1e-10
            r[col] = v
    return out, len(cache)


def run(pool, jobs, scored):
    results = list(pool.map(issue, [a for a in jobs if a["kind"] == "real"], chunksize=2))
    issued = [r for rows, _ in results for r in rows]
    assert len(issued) == 372
    records = {(int(r.jid), int(r.h)): r for r in scored[scored.kind == "real"].itertuples()}
    rowset = []
    obs = {(r.point, r.segment, r.date): float(r.value) for r in observations_db().itertuples()}
    for r in issued:
        key = (r["jid"], r["h"])
        target = (r["point"], r["segment"], r["target_date"])
        if target not in obs:
            assert key not in records
            continue
        label = records[key]
        actual = obs[target] - r["current"]
        assert abs(actual - label.actual) < 1e-11 and abs(r["full"] - label.trial) < 1e-10
        rowset.append(dict(**r, actual=actual))
    assert len(rowset) == len(records) == 196
    labels = {
        "full": "PC-STAF",
        "G1": "Without most recent observed rate",
        "G2": "Without second most recent observed rate",
        "G3": "Without third and fourth most recent rates",
        "G4": "Without fifth to seventh most recent rates",
        "G5": "Without earlier rates at the same point",
        "G6": "Without spatial dependence and observation timing",
    }
    results = []
    for h, N in [("1", 117), ("3", 79)]:
        x = [r for r in rowset if r["h"] == int(h)]
        assert len(x) == N and len({(r["point"], r["segment"], r["origin"]) for r in x}) == N
        y = [float(r["actual"]) for r in x]
        sst = math.fsum((z - statistics.fmean(y)) ** 2 for z in y)
        for m, desc in labels.items():
            ae = [abs(float(r[m]) - val) for r, val in zip(x, y)]
            sse = math.fsum(e * e for e in ae)
            ape = [e / abs(z) for e, z in zip(ae, y) if abs(z) > 1e-10]
            scores = dict(
                r2=1 - sse / sst,
                mae=statistics.fmean(ae),
                mse=sse / N,
                rmse=math.sqrt(sse / N),
                mape=statistics.fmean(ape) * 100,
            )
            if m == "full":
                base = scores["rmse"]
            pct = 100 * (scores["rmse"] / base - 1)
            results.append(
                {
                    "Setting": m,
                    "Input ablation": desc,
                    "Horizon (days)": int(h),
                    "Targets": N,
                    "MAPE targets": len(ape),
                    "Increment R²": scores["r2"],
                    "MAE (mm)": scores["mae"],
                    "MSE (mm²)": scores["mse"],
                    "RMSE (mm)": scores["rmse"],
                    "MAPE (%)": scores["mape"],
                    "Relative RMSE change (%)": pct,
                }
            )
    return pd.DataFrame(results)
