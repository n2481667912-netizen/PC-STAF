"""Calibrate prediction intervals and estimate empirical coverage under three evaluation scenarios."""

from math import fsum
from collections import defaultdict, Counter
import pandas as pd
from observations import day as shift, dates as report_dates, csv, RAW, M as model
from sensitivity import subsets

END = "2026-03-19"
levels = (90, 95)


def match(a, b, tol=1.0e-11):
    assert abs(float(a) - float(b)) <= tol, (a, b)


def worker(args):
    p, s, t, x, rd = args
    assert (
        model.FIT_N == 8 and model.LAMBDA == 1000 and model.TAUS.tolist() == [1.0, 3.0, 7.0, 14.0]
    )
    own = x[(x.point == p) & (x.segment == s)].sort_values("date")
    assert len(own) >= model.FIT_N and max(rd) < t == own.date.iloc[-1] == x.date.max() <= END
    kwargs = dict(report_dates=rd, complete_through=shift(t, -1), batch_ready=True)
    issue = model.forecast(x, p, s, t, **kwargs)
    v = float(own.value.iloc[-1])
    result = []
    for h in [1, 3]:
        z = issue["increments"][h]
        match(z + v, issue["cumulative"][h])
        result.append(
            {
                "Monitoring point": p,
                "Segment": s,
                "Forecast origin": t,
                "Horizon (days)": h,
                "Target date": shift(t, h),
                "Observed displacement at origin (mm)": v,
                "Predicted increment (mm)": float(z),
            }
        )
    return result


def calibrate(pool):
    x = csv(RAW / "prefix.csv").sort_values(["point", "segment", "date"]).reset_index(drop=True)
    dates = [d for d in report_dates() if d <= END]
    assert len(dates) == 64
    assert max(dates) == END == x.date.max() and not x.duplicated(["point", "date"]).any()
    assert set(x.date) <= set(dates) and len(x) == 169 and len(x.point.unique()) == 7
    assert len(set(dates)) == len(dates)
    tasks = []
    for (p, s), group in x.groupby(["point", "segment"]):
        for t in group.date.tolist()[7:]:
            tasks.append((p, int(s), t, x[x.date <= t].copy(), [d for d in dates if d < t]))
    tasks.sort(key=lambda a: (a[2], a[0], a[1]))
    assert len(tasks) == 120
    forecasts = [r for pack in pool.map(worker, tasks, chunksize=3) for r in pack]
    assert len(forecasts) == 240
    truth = {(r.point, r.segment, r.date): float(r.value) for r in x.itertuples()}
    errors = defaultdict(list)
    for r in forecasts:
        u = r["Target date"]
        h = r["Horizon (days)"]
        p = r["Monitoring point"]
        s = r["Segment"]
        obs = truth.get((p, s, u))
        assert obs is None or u <= END
        if obs is not None:
            dy = obs - r["Observed displacement at origin (mm)"]
            err = abs(dy - r["Predicted increment (mm)"])
            errors[h].append(err)
        r["scored"] = obs is not None
    intervals = []
    for h in [1, 3]:
        selected = [r for r in forecasts if r["Horizon (days)"] == h and r["scored"]]
        probs = sorted(errors[h])
        n = len(probs)
        assert n == len(selected)
        for level in levels:
            # Compute the error rank using integer arithmetic.
            k = ((n + 1) * level + 99) // 100
            assert 1 <= k <= n, "Insufficient calibration data"
            q = probs[k - 1]
            intervals.append(
                {
                    "Horizon (days)": h,
                    "Nominal coverage (%)": level,
                    "Calibration samples": n,
                    "Forecast origins": len(tasks),
                    "Origin dates": len({r["Forecast origin"] for r in selected}),
                    "Points": len({r["Monitoring point"] for r in selected}),
                    "First origin date": min(r["Forecast origin"] for r in selected),
                    "Last origin date": max(r["Forecast origin"] for r in selected),
                    "First target date": min(r["Target date"] for r in selected),
                    "Last target date": max(r["Target date"] for r in selected),
                    "Error order statistic": k,
                    "Half-width (mm)": q,
                    "Interval width (mm)": 2 * q,
                    "Development-period coverage (%)": 100 * sum(x <= q for x in probs) / n,
                }
            )
    assert [len(errors[1]), len(errors[3])] == [102, 86]
    return intervals


def evaluate(intervals, t, summary):
    limits = {(z["Horizon (days)"], z["Nominal coverage (%)"]): z for z in intervals}
    assert len(limits) == 4 and min(t.origin) > END and min(t.target_date) > END
    cases = defaultdict(list)
    reference = {}
    for sc, scene, frame in subsets(t):
        if sc not in ("post", "post_paired", "post_mask"):
            continue
        for h, sub in frame.groupby("h", sort=False):
            q = summary[
                (summary["Scope"] == scene)
                & (summary["Horizon (days)"] == h)
                & (summary["Code"] == "base")
            ]
            assert len(q) == 1
            a = q.iloc[0]
            reference[sc, h] = {
                "scene": scene,
                "n": a["Targets"],
                "windows": a["Scored records"],
                "mse": a["MSE (mm²)"],
            }
            cases[sc, h] = sub.to_dict("records")
    rows = []
    scores = []
    for sc in ("post", "post_paired", "post_mask"):
        for h in (1, 3):
            ref = reference[sc, h]
            group = cases[sc, h]
            counts = Counter((r["point"], r["segment"], r["origin"], h) for r in group)
            N = len(counts)
            assert N == int(ref["n"]) and len(group) == int(ref["windows"])
            if sc != "post_mask":
                assert len(group) == N
            for c in levels:
                bound = limits[h, c]
                q = bound["Half-width (mm)"]
                results = []
                for r in group:
                    n = counts[r["point"], r["segment"], r["origin"], h]
                    dp = float(r["trial"])
                    dy = float(r["actual"])
                    base = float(r["current"])
                    lo, hi = dp - q, dp + q
                    y = base + dy
                    prediction = base + dp
                    match(y, r["observed"])
                    match(prediction, r["level"])
                    hit = lo <= dy <= hi
                    assert hit == (base + lo <= y <= base + hi)
                    res = {
                        "Scope": ref["scene"],
                        "Horizon (days)": h,
                        "Nominal coverage (%)": c,
                        "Origin ID": r["jid"],
                        "Monitoring point": r["point"],
                        "Segment": r["segment"],
                        "Forecast origin": r["origin"],
                        "Target date": r["target_date"],
                        "Previous visible date": r["start"],
                        "Gap (days)": int(r["gap"]),
                        "Windows per target": n,
                        "Scoring weight": 1 / n,
                        "Observed displacement at origin (mm)": base,
                        "Predicted increment (mm)": dp,
                        "Increment lower bound (mm)": lo,
                        "Increment upper bound (mm)": hi,
                        "Observed increment (mm)": dy,
                        "Predicted cumulative displacement (mm)": prediction,
                        "Cumulative lower bound (mm)": base + lo,
                        "Cumulative upper bound (mm)": base + hi,
                        "Observed cumulative displacement (mm)": y,
                        "Width (mm)": 2 * q,
                        "Covered": int(hit),
                        "Below lower bound": int(dy < lo),
                        "Above upper bound": int(dy > hi),
                    }
                    assert (
                        sum(res[k] for k in ("Covered", "Below lower bound", "Above upper bound"))
                        == 1
                    )
                    results.append(res)
                rows.extend(results)

                def aggregate(key):
                    return fsum(r[key] * r["Scoring weight"] for r in results) / N

                match(fsum(r["Scoring weight"] for r in results), N)
                match(aggregate("Width (mm)"), 2 * q)
                match(
                    fsum(
                        (r["Observed increment (mm)"] - r["Predicted increment (mm)"]) ** 2
                        * r["Scoring weight"]
                        for r in results
                    )
                    / N,
                    ref["mse"],
                )
                cover = aggregate("Covered") * 100
                score = {
                    "Scope": ref["scene"],
                    "Horizon (days)": h,
                    "Nominal coverage (%)": c,
                    "Calibration samples": bound["Calibration samples"],
                    "Error order statistic": bound["Error order statistic"],
                    "Targets": N,
                    "Scored records": len(results),
                    "Half-width (mm)": q,
                    "Mean width (mm)": aggregate("Width (mm)"),
                    "Empirical coverage (%)": cover,
                    "Below lower bound (%)": aggregate("Below lower bound") * 100,
                    "Above upper bound (%)": aggregate("Above upper bound") * 100,
                    "Coverage minus nominal (percentage points)": cover - c,
                }
                match(cover + score["Below lower bound (%)"] + score["Above upper bound (%)"], 100)
                scores.append(score)
    assert len(rows) == 2540 and len(scores) == 12
    return pd.DataFrame(scores), pd.DataFrame(rows)
