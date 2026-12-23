"""Compare the Chengbei and Huangyan forecasts with the archived displacement predictions."""
from pathlib import Path
import csv
import pandas as pd
from pcstaf import forecast

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parent / "Study" / "input"

def main():
    history = pd.read_csv(INPUT / "asof.csv", float_precision="round_trip")
    origin = "2021-03-03"
    assert history.date.max() == origin and history.point.nunique() == 14
    assert len(history) == 1339
    issued = {}
    for (point, segment), group in history.groupby(["point", "segment"]):
        assert sorted(group.date)[-2:] == ["2021-02-04", origin]
        key = point, int(segment)
        issued[key] = forecast(history, point, segment, origin)["increments"]
    with (INPUT / "paired.csv").open(encoding="utf-8-sig", newline="") as stream:
        pairs = list(csv.DictReader(stream))
    external = [row for row in pairs if row["place"] == "hy"]
    assert len(external) == 28 and len({(row["point"], row["h"]) for row in external}) == 28
    diff = []
    for row in external:
        value = issued[row["point"], int(row["segment"])][int(row["h"])]
        diff.append(abs(value - float(row["direction"])))
    assert max(diff) < 1e-9, max(diff)
    print("Huangyan:", len(diff), "maximum absolute difference", max(diff))
    city = {(r["point"], r["segment"], r["origin"], r["left"], r["h"]): float(r["direction"])
            for r in pairs if r["place"] == "city"}
    with (ROOT / "results" / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        pred = {(r["point"], r["segment"], r["origin"], r["start"], r["h"]): float(r["predicted_increment_mm"])
                for r in csv.DictReader(stream)}
    assert len(city) == len(pred) == 1128 and city.keys() == pred.keys()
    maximum = max(abs(city[k] - pred[k]) for k in pred)
    assert maximum < 1e-9, maximum
    print("Chengbei:", len(pred), "maximum absolute difference", maximum)

if __name__ == "__main__":
    main()
