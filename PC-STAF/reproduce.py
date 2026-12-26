import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

try:
    import numpy as np
    import pandas as pd
    from pcstaf import forecast
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"{exc}. Run python -m pip install -r requirements.txt first."
    ) from exc

ROOT = Path(__file__).resolve().parent
FIRST_ORIGIN = "2026-03-20"
KEY = ["point", "segment", "origin"]
HORIZONS = (1, 3)


def load_readings():
    data = pd.read_csv(
        ROOT / "rear.csv",
        dtype={"point": str, "date": str, "value": float, "segment": int},
    )
    if len(data) != 377 or data.point.nunique() != 10 or data.isna().any().any():
        raise ValueError("Expected 377 complete observations at 10 monitoring points.")
    if data.duplicated(["point", "date"]).any() or not np.isfinite(data.value).all():
        raise ValueError("Duplicate or nonfinite observation.")
    data["date"] = data.date.map(lambda s: date.fromisoformat(s).isoformat())
    return data.sort_values(["point", "segment", "date"]).reset_index(drop=True)


def origins(data):
    for (point, segment), group in data.groupby(["point", "segment"]):
        dates = group.date.tolist()
        for i, origin in enumerate(dates):
            if origin < FIRST_ORIGIN or i < 7:
                continue
            yield point, segment, origin, dates[i - 1], "Observed"
            for gap in range(2, 21):
                j = i - gap
                if j < 6 or dates[j] < FIRST_ORIGIN:
                    break
                if (
                    date.fromisoformat(origin) - date.fromisoformat(dates[j])
                ).days != gap:
                    break
                yield point, segment, origin, dates[j], "Simulated"


def initialize(data):
    global readings, calendar
    readings = data
    calendar = set(data.date)


def predict(job):
    point, segment, origin, start, scenario = job
    visible = readings.loc[readings.date <= origin]
    if scenario == "Simulated":
        hidden = (
            (visible.point == point)
            & (visible.segment == segment)
            & (visible.date > start)
            & (visible.date < origin)
        )
        visible = visible.loc[~hidden]
    result = forecast(visible, point, segment, origin, report_dates=calendar)
    day = date.fromisoformat(origin)
    return [
        dict(
            point=point,
            segment=segment,
            origin=origin,
            start=start,
            scenario=scenario,
            gap_days=(day - date.fromisoformat(start)).days,
            h=h,
            target_date=(day + timedelta(days=h)).isoformat(),
            predicted_increment_mm=result["increments"][h],
            predicted_level_mm=result["cumulative"][h],
        )
        for h in HORIZONS
    ]


def score_rows(predictions, data):
    scored = pd.DataFrame(predictions)
    for field, stamp in [
        ("current_mm", "origin"),
        ("observed_level_mm", "target_date"),
    ]:
        observed = data.rename(columns={"date": stamp, "value": field})
        scored = scored.merge(
            observed, on=["point", "segment", stamp], validate="many_to_one"
        )
    scored["observed_increment_mm"] = scored.observed_level_mm - scored.current_mm
    return scored


def metrics(group):
    counts = group.groupby(KEY + ["h"]).h.transform("size").to_numpy()
    weights = 1.0 / counts
    weights /= weights.sum()
    y = group.observed_increment_mm.to_numpy()
    level = group.observed_level_mm.to_numpy()
    err = group.predicted_increment_mm.to_numpy() - y
    mse = weights @ (err**2)
    valid = np.abs(y) > 1e-10
    return dict(
        Rows=len(group),
        Targets=group.groupby(KEY).ngroups,
        R2_increment=1 - mse / (weights @ ((y - weights @ y) ** 2)),
        R2_level=1 - mse / (weights @ ((level - weights @ level) ** 2)),
        MAE_mm=weights @ np.abs(err),
        MSE_mm2=mse,
        RMSE_mm=np.sqrt(mse),
        MAPE_pct=100
        * np.average(np.abs(err[valid] / y[valid]), weights=weights[valid]),
    )


def summarize(rows):
    real = rows[rows.scenario == "Observed"]
    common = real[real.groupby(KEY).h.transform("nunique") == len(HORIZONS)]
    groups = [
        (3, "All", real),
        (4, "Common", common),
        (5, "Simulated", rows[rows.scenario == "Simulated"]),
        (6, "Daily", real[real.gap_days == 1]),
        (6, "Resumed", real[real.gap_days > 1]),
    ]
    return pd.DataFrame(
        [
            dict(Table=table, Scenario=name, Days=h, **metrics(q))
            for table, name, group in groups
            for h, q in group.groupby("h")
        ]
    )


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the PC-STAF forecasts and metrics from rear.csv."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Worker processes (default up to 8).",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 61:
        parser.error("Use between 1 and 61 workers.")
    data = load_readings()
    jobs = list(origins(data))
    print(
        f"PC-STAF | {len(data)} observations | {len(jobs)} forecast origins and windows | {args.workers} workers",
        flush=True,
    )
    if args.workers == 1:
        initialize(data)
        forecasts = [row for job in jobs for row in predict(job)]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize, initargs=(data,)
        ) as pool:
            forecasts = [
                row for pair in pool.map(predict, jobs, chunksize=3) for row in pair
            ]
    rows = score_rows(forecasts, data)
    summary = summarize(rows)
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    rows.to_csv(folder / "predictions.csv", index=False)
    summary.to_csv(folder / "metrics.csv", index=False)
    print(summary.to_string(index=False, float_format=str))
    print(f"Results saved in {folder}")


if __name__ == "__main__":
    main()
