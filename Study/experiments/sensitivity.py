"""Evaluate parameter sensitivity, structural ablations and constraint effects with equal weight per target."""

import numpy as np
import pandas as pd
from observations import db, csv, STUDY
from variants import LAM, SHORT, SCALE, NOISE, E

KEY = ["cohort", "point", "segment", "origin", "h"]
names = {
    "base": "PC-STAF",
    "M3_off": "Without M3 recovery",
    "M3M4_off": "Without M3 or joint constraints",
    "nonnegative_only": "Nonnegativity only",
    "nonnegative_monotone": "Nonnegativity and monotonic cumulative increments",
    "nonnegative_decay": "Nonnegativity and a nonincreasing mean daily rate",
    "fast": "Shorter scales favored (4:3:2:1)",
    "slow": "Longer scales favored (1:2:3:4)",
    "tau1": "1-day scale only",
    "tau3": "3-day scale only",
    "tau7": "7-day scale only",
    "tau14": "14-day scale only",
    "q_half": "Process noise q × 0.5",
    "q_double": "Process noise q × 2",
    "r_half": "Observation variance r × 0.5",
    "r_double": "Observation variance r × 2",
    "p_half": "Initial covariance P₀ × 0.5",
    "p_double": "Initial covariance P₀ × 2",
    "d2": "Maximum short interval of 2 days",
    "d4": "Maximum short interval of 4 days",
    "n3": "Last 3 short intervals",
    "n5": "Last 5 short intervals",
    "half04": "Rate factor of 0.4",
    "half06": "Rate factor of 0.6",
    "off_short": "Without point-specific short-interval recovery",
    "off_own": "Without point-specific short- and long-term recovery",
    "off_long": "Without the long-term rate (original two windows)",
    "off_group": "Without the same-batch response",
    "off_edge": "Without daily updates from peripheral points",
    "off_spatial": "Without same-batch or peripheral responses",
    "off_daily": "Without daily updates after resumption",
    "fixed_ratio": "Fixed persistence ratio for rapid decay",
    "no_bg_fixed": "Without the background rate (fixed noise)",
    "window12": "State estimation from the last 12 observations",
    "windowAll": "State estimation from the entire segment",
    "reduced": "Without the background rate (noise re-estimated)",
    "reduced7": "Single rate at the 7-day scale (noise re-estimated)",
    "no_anchor": "Without anchoring (origin shifted after constraints)",
    "no_anchor_old": "Without anchoring (original order)",
}
names.update(
    {"L" + str(k): ("λ=0 (no soft constraints)" if k == 0 else "λ=" + str(k)) for k in LAM}
)
sections = {
    "Reference": ["base"],
    "Joint constraint weight": ["L" + str(k) for k in LAM],
    "Time scale weights": list(SCALE),
    "Noise and initialization": list(NOISE),
    "Short-interval threshold": list(SHORT) + ["half04", "half06"],
    "State structure and window": ["reduced", "reduced7", "no_bg_fixed", "window12", "windowAll"],
    "Recovery mechanism": [
        "M3_off",
        "M3M4_off",
        "off_own",
        "off_short",
        "off_long",
        "fixed_ratio",
        "off_group",
        "off_edge",
        "off_spatial",
        "off_daily",
    ],
    "Constraint components": ["nonnegative_only", "nonnegative_monotone", "nonnegative_decay"],
    "Anchoring": ["no_anchor", "no_anchor_old"],
}
kind = {k: g for g, vals in sections.items() for k in vals}
assert set(kind) == set(names)


def match_observations(rows):
    """Match forecasts to observations by monitoring point, segment, date and forecast horizon."""
    raw = pd.DataFrame(rows)
    assert len(raw) == 1560 and not raw.duplicated(["jid", "h"]).any()
    actual = db().rename(columns={"date": "target_date", "value": "observed"})
    t = raw.merge(
        actual, on=["point", "segment", "target_date"], how="inner", sort=False, validate="m:1"
    )
    t["actual"] = t.observed - t.current
    t["paired"] = t.kind.eq("real") & t.groupby("jid").h.transform("size").eq(2)
    assert len(t) == 1128 and t.paired.sum() == 142 and t.kind.eq("real").sum() == 196
    assert set(kind) == set(raw.columns[raw.columns.get_loc("base") :])
    assert abs(t.base - t.trial).max() < E
    return t


def crosscheck(t):
    """Compare PC-STAF forecasts from both calculations at the same forecast origins."""
    baseline = csv(STUDY.parent / "PC-STAF" / "results" / "predictions.csv")
    matched = t.merge(
        baseline, on=["point", "segment", "start", "origin", "target_date", "h"], validate="1:1"
    )
    assert len(matched) == len(baseline) == len(t)
    assert abs(matched.observed_increment_mm - matched.actual).max() < E
    delta = abs(matched.predicted_increment_mm - matched.trial).max()
    assert delta < E, delta
    return delta


def subsets(t):
    r = t.kind.eq("real")
    yield "post", "All observed origins", t[r]
    yield "post_paired", "Common origins", t[r & t.paired]
    yield "post_mask", "Simulated gaps", t[t.kind.eq("mask")]
    yield "g1", "Daily monitoring", t[r & (t.gap == 1)]
    yield "gplus", "Resumed monitoring", t[r & (t.gap > 1)]


def score(x):
    cols = list(kind)
    w = 1 / x.groupby(KEY).jid.transform("size").to_numpy()
    n = round(w.sum())
    y = x.actual.to_numpy()
    p = x[cols].to_numpy()
    nz = abs(y) > E
    e = p - y[:, None]
    sst = w @ ((y - w @ y / n) ** 2)
    mae = w @ abs(e) / n
    mse = w @ (e * e) / n
    rmse = np.sqrt(mse)
    delta = p - x.base.to_numpy()[:, None]
    touched = abs(delta) > E
    keys = pd.factorize(pd.MultiIndex.from_frame(x[KEY]))[0]
    changed = np.zeros((n, len(cols)), bool)
    np.logical_or.at(changed, keys, touched)
    sq = np.zeros((n, len(cols)), float)
    np.add.at(sq, keys, (e * e) * w[:, None])
    gain = sq[:, [0]] - sq
    values = {
        "Increment R²": 1 - mse * n / sst if sst > E else np.nan,
        "MAE (mm)": mae,
        "MSE (mm²)": mse,
        "RMSE (mm)": rmse,
        "MAPE (%)": 100 * w[nz] @ abs(e[nz] / y[nz, None]) / w[nz].sum() if nz.any() else np.nan,
        "MAPE targets": round(w[nz].sum()),
        "Bias (mm)": w @ e / n,
        "RMSE change vs. PC-STAF (%)": 100 * (rmse / rmse[0] - 1),
        "R² change vs. PC-STAF": (mse[0] - mse) * n / sst if sst > E else np.nan,
        "Changed records": touched.sum(axis=0),
        "Changed targets": changed.sum(axis=0),
        "Targets with lower squared error": (gain > E).sum(axis=0),
        "Targets with higher squared error": (gain < -E).sum(axis=0),
        "Maximum forecast change (mm)": abs(delta).max(axis=0),
    }
    return pd.DataFrame(
        {
            "Category": [kind[k] for k in cols],
            "Code": cols,
            "Setting": [names[k] for k in cols],
            "Targets": n,
            "Scored records": len(y),
            **values,
        }
    )


def compare(t):
    out = []
    for _, scene, f in subsets(t):
        for h, x in f.groupby("h"):
            val = score(x)
            val.insert(0, "Horizon (days)", h)
            val.insert(0, "Scope", scene)
            out.append(val)
    summary = pd.concat(out, ignore_index=True)
    sensitivity = summary[summary["Category"].isin(list(sections)[:5])]
    structural = summary[
        summary["Category"].isin(
            [
                "Reference",
                "Recovery mechanism",
                "State structure and window",
                "Constraint components",
                "Anchoring",
            ]
        )
        | summary["Code"].isin(["tau7", "L0"])
    ]
    return summary, sensitivity, structural


def accel(t):
    columns = {
        "L0": ["Unconstrained 1-day increment (mm)", "Unconstrained 3-day increment (mm)"],
        "nonnegative_only": [
            "Nonnegativity only 1-day increment (mm)",
            "Nonnegativity only 3-day increment (mm)",
        ],
        "nonnegative_monotone": [
            "Nonnegativity and monotonicity 1-day increment (mm)",
            "Nonnegativity and monotonicity 3-day increment (mm)",
        ],
        "nonnegative_decay": [
            "Nonnegativity and rate decay 1-day increment (mm)",
            "Nonnegativity and rate decay 3-day increment (mm)",
        ],
        "base": ["PC-STAF 1-day increment (mm)", "PC-STAF 3-day increment (mm)"],
    }
    z = t[(t.kind == "real") & t.paired].copy()
    keys = ["point", "segment", "origin", "jid"]
    x = z[z.h == 1].set_index(keys).sort_index()
    y = z[z.h == 3].set_index(keys).sort_index()
    assert len(x) == len(y) == 71 and x.index.equals(y.index)
    assert (x.gap == 1).all()
    one = x.actual.to_numpy()
    three = y.actual.to_numpy()
    acc = three > 3 * one + E
    flags = {
        "All common origins": np.ones(len(x), bool),
        "Higher mean daily increment on days 2-3 than on day 1": acc,
        "Nonnegative day 1 increment": acc & (one >= -E),
        "Negative day 1 increment": acc & (one < -E),
        "Other common origins": ~acc,
    }
    violation = acc | (one < -E) | (three < one - E)
    table = x.index.to_frame(index=False)
    table.columns = ["Monitoring point", "Segment", "Forecast origin", "ID"]
    table["Observed 1-day increment (mm)"] = one
    table["Observed 3-day increment (mm)"] = three
    table["Mean rate on days 2-3 minus day 1 (mm/day)"] = (three - 3 * one) / 2
    table["Any 3-day constraint violated"] = np.where(violation, "Yes", "No")
    table["Mean rate on days 2-3 above day 1"] = np.where(acc, "Yes", "No")
    rows = []
    for k in ["L0", "nonnegative_only", "nonnegative_monotone", "nonnegative_decay", "base"]:
        a = x[k].to_numpy()
        b = y[k].to_numpy()
        table[columns[k][0]] = a
        table[columns[k][1]] = b
        for title, mask in flags.items():
            if not mask.any():
                continue
            for h, obs, p, old in [(1, one, a, x.L0.to_numpy()), (3, three, b, y.L0.to_numpy())]:
                e = p[mask] - obs[mask]
                eo = old[mask] - obs[mask]
                dp = p[mask] - old[mask]
                rows.append(
                    {
                        "Observed pattern": title,
                        "Setting": names[k],
                        "Code": k,
                        "Horizon (days)": h,
                        "Targets": len(e),
                        "Origin dates": x.index.get_level_values("origin")[mask].nunique(),
                        "Constraint violations": int(violation[mask].sum()),
                        "RMSE (mm)": np.sqrt(np.mean(e * e)),
                        "MAE (mm)": np.mean(abs(e)),
                        "Bias (mm)": np.mean(e),
                        "Underestimates": int((e < -E).sum()),
                        "Downward adjustments": int((dp < -E).sum()),
                        "Upward adjustments": int((dp > E).sum()),
                        "New underestimates": int(((eo >= -E) & (e < -E)).sum()),
                        "Increases in absolute error": int((abs(e) > abs(eo) + E).sum()),
                        "Decreases in absolute error": int((abs(e) < abs(eo) - E).sum()),
                        "Mean adjustment (mm)": np.mean(dp),
                        "Maximum downward adjustment (mm)": max(0.0, -min(dp)),
                        "RMSE change vs. unconstrained (%)": 100
                        * (np.sqrt(np.mean(e * e) / np.mean(eo * eo)) - 1),
                    }
                )
    table["Change in 3-day forecast (mm)"] = (
        table["PC-STAF 3-day increment (mm)"] - table["Unconstrained 3-day increment (mm)"]
    )
    table["Change in 3-day absolute error (mm)"] = abs(
        table["PC-STAF 3-day increment (mm)"] - three
    ) - abs(table["Unconstrained 3-day increment (mm)"] - three)

    return pd.DataFrame(rows), table


def ranges(summary):
    cols = ["Scope", "Horizon (days)", "Category"]
    s = summary[
        summary["Category"].isin(
            [
                "Time scale weights",
                "Noise and initialization",
                "Short-interval threshold",
                "Joint constraint weight",
            ]
        )
    ].copy()
    a = []
    for (scene, h, c), x in s.groupby(cols, sort=False):
        primary = summary[
            (summary["Scope"] == scene)
            & (summary["Horizon (days)"] == h)
            & (summary["Code"] == "base")
        ].iloc[0]
        x = pd.concat([primary.to_frame().T, x], ignore_index=True)
        a.append(
            {
                "Scope": scene,
                "Horizon (days)": h,
                "Category": c,
                "PC-STAF R²": primary["Increment R²"],
                "Minimum R²": x["Increment R²"].min(),
                "Maximum R²": x["Increment R²"].max(),
                "PC-STAF RMSE (mm)": primary["RMSE (mm)"],
                "Minimum RMSE (mm)": x["RMSE (mm)"].min(),
                "Maximum RMSE (mm)": x["RMSE (mm)"].max(),
                "Minimum RMSE change (%)": x["RMSE change vs. PC-STAF (%)"].min(),
                "Maximum RMSE change (%)": x["RMSE change vs. PC-STAF (%)"].max(),
            }
        )
    return pd.DataFrame(a)
