"""Evaluate PC-STAF and 13 baseline models for 1-day and 3-day displacement forecasting.
The default analysis uses the archived forecasts and model weights.
The --check-baselines option also recomputes the 11 reference baselines for both sites and the warning simulations.
See README.md for the Python environments and model training procedure.
The supplementary analyses use the Chengbei observations.
"""

import argparse
import sys
from pathlib import Path
from subprocess import run

ROOT = Path(__file__).resolve().parent


def execute(script, *args):
    path = ROOT / script
    run([sys.executable, "-B", str(path), *args], cwd=path.parent, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--check-baselines", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 61:
        parser.error("The number of worker processes must be between 1 and 61.")
    execute("PC-STAF/reproduce.py", "--workers", str(args.workers))
    execute("PC-STAF/check_sites.py")
    if args.check_baselines:
        execute("Study/baselines.py", "--workers", str(args.workers), "--alarms")
    for script in ["score.py", "verify.py", "twosites.py"]:
        execute("Study/" + script)
    execute("Study/experiments/run_experiments.py", "--workers", str(args.workers))
    execute("Study/report.py")
