"""Compare the dual-rate state-space model with PC-STAF and its ablation variants."""

import math, statistics
import numpy as np
from observations import M as model, db as observations, dates, day, robust_state


def issue(a):
    p, seg, t = a["point"], int(a["segment"]), a["origin"]
    db, calendar = observations(), dates()
    visible = db.loc[db.date <= t].copy()
    local = visible.loc[(visible.point == p) & (visible.segment == seg)].tail(8)
    ds = tuple(local.date)
    y = local.value.to_numpy(dtype=float)
    assert len(ds) == 8 and ds[-2:] == (a["start"], t) and "|".join(ds) == a["dates"]
    assert t == visible.date.max() and t >= "2026-03-20"
    # The original model propagates each filtered displacement estimate.
    # The forecast increment is measured relative to the observed displacement at the origin.
    states, retry = robust_state(ds, y, 8)
    experts = states["experts"]
    assert [e["tau"] for e in experts] == [1, 3, 7, 14]
    levels = np.array([e["state"][0] for e in experts])
    anchor = float(np.mean(levels))
    # Compute the PC-STAF reference forecast at the same origin.
    full = model.forecast(
        visible,
        p,
        seg,
        t,
        report_dates=[u for u in calendar if u < t],
        complete_through=day(t, -1),
        batch_ready=True,
    )
    out = []
    for h in (1, 3):
        inc = np.array(
            [
                e["increments"][h] if h in e["increments"] else e["increments"][str(h)]
                for e in experts
            ]
        )
        level = float(np.mean(levels + inc))
        delta = level - float(y[-1])
        trial = float(full["increments"][h])
        assert abs((anchor - y[-1]) + inc.mean() - delta) < 1e-11
        assert abs(full["cumulative"][h] - (y[-1] + trial)) < 1e-11
        assert np.isfinite([delta, trial]).all()
        out.append(
            dict(
                jid=a["jid"],
                point=p,
                segment=seg,
                origin=t,
                start=a["start"],
                gap_days=a["gap"],
                history_dates=a["dates"],
                h=h,
                target_date=day(t, h),
                current=y[-1],
                filtered_mean=anchor,
                state_increment=float(inc.mean()),
                original=delta,
                model_increment=trial,
                original_level=level,
                model_level=full["cumulative"][h],
                fit_retry=retry,
            )
        )
    return out


def original_scores(pool, jobs, scored):
    observed = [a for a in jobs if a["kind"] == "real"]
    sent = [r for row in pool.map(issue, observed, chunksize=2) for r in row]
    assert len(sent) == 372
    labels = {(int(r.jid), int(r.h)): r for r in scored[scored.kind == "real"].itertuples()}
    readings = {(r.point, r.segment, r.date): float(r.value) for r in observations().itertuples()}
    pair = []
    for r in sent:
        key = (r["jid"], r["h"])
        target = (r["point"], r["segment"], r["target_date"])
        if target not in readings:
            assert key not in labels
            continue
        obs = readings[target] - r["current"]
        assert (
            abs(labels[key].actual - obs) < 1e-10
            and abs(labels[key].trial - r["model_increment"]) < 1e-10
        )
        pair.append(dict(**r, actual=obs))
    assert len(pair) == len(labels) == 196
    table = {}
    for h, n, nz in [(1, 117, 117), (3, 79, 75)]:
        a = [r for r in pair if int(r["h"]) == h]
        y = [float(r["actual"]) for r in a]
        assert len(y) == n and sum(abs(u) > 1e-10 for u in y) == nz
        avg = statistics.fmean
        sst = math.fsum((u - avg(y)) ** 2 for u in y)
        for name in ("original", "model_increment"):
            ae = [abs(float(r[name]) - u) for r, u in zip(a, y)]
            sse = math.fsum(x**2 for x in ae)
            metrics = [
                1 - sse / sst,
                avg(ae),
                sse / n,
                math.sqrt(sse / n),
                100 * avg(v / abs(u) for v, u in zip(ae, y) if abs(u) > 1e-10),
            ]
            table[h, name] = metrics[:4] + [metrics[4] / 100]
    return table


labels = [
    ("base", "Full model", "PC-STAF"),
    ("original", "Joint ablation", "Original dual-rate multiscale model"),
    ("reduced", "M1", "Without the background rate"),
    ("windowAll", "M1", "All observations in the same segment"),
    ("reduced7", "M1 and M2", "Single rate at the 7-day scale"),
    ("tau1", "M2", "1-day scale only"),
    ("tau3", "M2", "3-day scale only"),
    ("tau7", "M2", "7-day scale only"),
    ("tau14", "M2", "14-day scale only"),
    ("M3_off", "M3", "Without gap-aware rate correction"),
    ("L0", "M4", "Without soft physical constraints"),
    ("nonnegative_only", "M4", "Nonnegativity only"),
    ("nonnegative_monotone", "M4", "Nonnegativity and monotonic cumulative increments"),
    ("nonnegative_decay", "M4", "Nonnegativity and a nonincreasing mean daily rate"),
    ("no_anchor", "M5", "Without observed displacement anchoring"),
]


def run(pool, jobs, scored, summary):
    reference = original_scores(pool, jobs, scored)
    selected = summary[summary["Scope"] == "All observed origins"]
    index = {(int(x["Horizon (days)"]), x["Code"]): x for x in selected.to_dict("records")}

    def scores(x):
        return [float(x[k]) for k in ["Increment R²", "MAE (mm)", "MSE (mm²)", "RMSE (mm)"]] + [
            float(x["MAPE (%)"]) / 100
        ]

    records = []
    for h, nt, nm in [(1, 117, 117), (3, 79, 75)]:
        assert (
            max(
                abs(a - b)
                for a, b in zip(reference[h, "model_increment"], scores(index[h, "base"]))
            )
            < 1e-12
        )
        for key, group, definition in labels:
            if key == "original":
                values = reference[h, "original"]
            else:
                row = index[h, key]
                assert int(row["MAPE targets"]) == nm and int(row["Targets"]) == nt
                values = scores(row)
            assert abs(values[2] - values[3] ** 2) < 1e-12
            records.append([h, group, definition] + values)
    assert len(records) == 30
    return records
