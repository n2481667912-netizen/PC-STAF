"""Export numerical results to CSV at the precision used in the analysis."""
import csv
from pathlib import Path

def fmt(v, kind="d"):
    return "" if v is None else str(v)


def save_csv(path, head, rows, kinds):
    assert len(kinds) == len(head) == len(set(head)), (head, kinds)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(head)
        for row in rows:
            assert len(row) == len(head), (path, len(row))
            w.writerow([fmt(a, k) for a, k in zip(row, kinds)])


def site_kinds(head):
    text = {"Scope", "Monitoring point", "Previous observation date", "Forecast origin", "Target date", "Model"}
    counts = {"Segment", "Horizon (days)", "Samples", "MAPE targets", "Runs"}
    return "".join("t" if s in text else "i" if s in counts or s.endswith(" rank")
                   else "%" if "(%)" in s else "d" for s in head)
