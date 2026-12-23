"""Run the supplementary analyses using the Chengbei monitoring records."""

import argparse
import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from observations import tasks, STUDY
import input_ablation
import intervals
import module_ablation
import sensitivity
import shapley
import variants


def run(workers, output):
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    if not 1 <= workers <= 61:
        raise ValueError("The number of worker processes must be between 1 and 61.")
    jobs = tasks()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        bounds = intervals.calibrate(pool)
        print("Interval calibration completed on 120 development origins.", flush=True)
        batches = list(pool.map(variants.job, jobs, chunksize=2))
        forecasts = [row for values, _ in batches for row in values]
        fits = [f for _, f in batches]
        scored = sensitivity.match_observations(forecasts)
        error = sensitivity.crosscheck(scored)
        print(
            "Chengbei:",
            len(scored),
            "matched forecasts, maximum difference from PC-STAF",
            error,
            flush=True,
        )
        all_scores, perturbations, structural = sensitivity.compare(scored)
        constraints, common = sensitivity.accel(scored)
        ranges = sensitivity.ranges(all_scores)
        coverage, detail = intervals.evaluate(bounds, scored, all_scores)
        groups = shapley.run(pool, jobs, fits, forecasts, scored)
        removed = input_ablation.run(pool, jobs, scored)
        modules = module_ablation.run(pool, jobs, scored, all_scores)

    outputs = {
        "sensitivity": perturbations,
        "structural_ablation": structural,
        "parameter_ranges": ranges,
        "constraint_effects": constraints,
        "common_origins": common,
        "shap_backgrounds": groups,
        "input_ablation": removed,
        "calibration": pd.DataFrame(bounds),
        "coverage": coverage,
        "intervals": detail,
    }
    output.mkdir(exist_ok=True, parents=True)
    for name, frame in outputs.items():
        assert not frame.empty and frame.columns.is_unique
        frame.to_csv(
            output / (name + ".csv"), index=False, encoding="utf-8-sig", lineterminator="\r\n"
        )
    (output / "records.json").write_text(
        json.dumps(modules, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    print(
        "Recalculated",
        len(outputs) + 1,
        "supplementary tables from",
        len(jobs),
        "forecast origins.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=STUDY / "results" / "experiments")
    args = parser.parse_args()
    run(args.workers, args.output)
