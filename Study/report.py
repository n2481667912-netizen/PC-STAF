"""Export the 28 result tables at the precision used in the analysis."""

import json, hashlib, csv, datetime, statistics as st
from digits import save_csv, site_kinds
from decimal import Decimal as Dec
from collections import Counter
import sys
from pathlib import Path
from collections import defaultdict

R = Path(__file__).resolve().parent
O = R / "results"
D = O / "evaluation"


def read(p):
    with (D / p).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


display = {}


def write(p, rows):
    display[p] = rows


def js(p):
    return json.loads((D / p).read_text(encoding="utf-8-sig"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


audit = js("verification.json")
audit2 = js("crosscheck.json")
for k, v in audit["csvs"].items():
    assert sha(D / k) == v
assert audit2["metric_count"] == 1440 and audit2["alert_cases_verified"] == 4000
met = read("metrics.csv")
tests = read("paired_tests.csv")
alarm = read("alarm.csv")
sc = dict(
    zip(
        ("actual", "paired", "mask", "daily", "gap", "hy"),
        (
            "All observed origins",
            "Common origins",
            "Simulated gaps",
            "Daily monitoring",
            "Resumed monitoring",
            "Huangyan external validation",
        ),
    )
)
getm = lambda x: "ET" if x == "ExtraTrees" else x

headers = [
    "Scenario",
    "Horizon (days)",
    "Scored records",
    "Unique targets",
    "MAPE targets",
    "Origin dates",
    "Points",
    "Model",
    "Runs",
    "Increment R²",
    "MAE (mm)",
    "MSE (mm²)",
    "RMSE (mm)",
    "MAPE (%)",
    "Cumulative R²",
    "Increment R² rank",
    "MAE rank",
    "MSE rank",
    "RMSE rank",
    "MAPE rank",
    "Increment R² SD across seeds",
    "RMSE SD across seeds (mm)",
    "MAE lower bound (mm)",
    "MAE upper bound (mm)",
    "RMSE lower bound (mm)",
    "RMSE upper bound (mm)",
]
write_m = [headers]
boot = {(r["scene"], r["h"], r["model"]): r for r in read("bootstrap.csv")}
for scene in sc:
    for h in "13":
        A = sorted(
            [r for r in met if (r["scene"], r["h"]) == (scene, h)], key=lambda t: int(t["r2_rank"])
        )
        assert len(A) == 14
        for t in A:
            ci = boot.get((scene, h, t["model"]), {})
            write_m.append(
                [
                    sc[scene],
                    h,
                    t["n"],
                    t["targets"],
                    t["mape_n"],
                    t["days"],
                    t["points"],
                    getm(t["model"]),
                    t["num_seeds"],
                    t["r2"],
                    t["mae"],
                    t["mse"],
                    t["rmse"],
                    float(t["mape"]) * 100,
                    t["level_r2"],
                    t["r2_rank"],
                    t["mae_rank"],
                    t["mse_rank"],
                    t["rmse_rank"],
                    t["mape_rank"],
                    t["r2_sd"],
                    t["rmse_sd"],
                ]
                + [ci.get(k, "") for k in ["mae_lo", "mae_hi", "rmse_lo", "rmse_hi"]]
            )
write("scores.csv", write_m)
write(
    "tests.csv",
    [
        [
            "Scenario",
            "Horizon (days)",
            "Baseline model",
            "MSE difference (baseline minus PC-STAF, mm²)",
            "Two-sided p",
            "Holm-adjusted p (13 tests)",
            "Significantly lower MSE for PC-STAF",
        ]
    ]
    + [
        [
            sc[r["scene"]],
            r["h"],
            getm(r["benchmark"]),
            r["delta_mse"],
            r["raw_p"],
            r["holm_p_13"],
            "Yes" if int(r["lower_and_significant"]) else "No",
        ]
        for r in tests
    ],
)
write(
    "warning.csv",
    [
        [
            "Warning criterion",
            "Model",
            "F1",
            "Rank",
            "Miss rate (%)",
            "False alarm rate (%)",
            "Mean effective lead time (days)",
            "Hits out of 50",
            "Misses out of 50",
            "False alarms out of 50",
            "Correct rejections out of 50",
        ]
    ]
    + [
        [
            ("Cumulative displacement" if r["event"] == "L" else "Sustained deformation rate"),
            getm(r["model"]),
            r["F1"],
            r["F1_rank"],
            float(r["fnr"]) * 100,
            float(r["fpr"]) * 100,
            r["lead"],
            r["tp"],
            r["fn"],
            r["fp"],
            50 - float(r["fp"]),
        ]
        for r in sorted(alarm, key=lambda t: (t["event"], int(t["F1_rank"])))
    ],
)
gru = defaultdict(list)
for fl in ("city_bench", "hy_bench"):
    for z in read("../../input/" + fl + ".csv"):
        if z["model"] == "GRU-gap":
            gru[z["point"], z["origin"], z.get("start", "2021-02-04"), z["h"]].append(
                float(z["prediction"])
            )
rows = read("matched.csv")
per = [
    [
        "Project",
        "Record type",
        "Monitoring point",
        "Segment",
        "Previous visible date",
        "Forecast origin",
        "Observed gap (days)",
        "Horizon (days)",
        "Target date",
        "Displacement at origin (mm)",
        "Observed cumulative displacement (mm)",
        "Observed increment (mm)",
        "PC-STAF increment (mm)",
        "GRU-gap mean increment (mm)",
        "LSTM mean increment (mm)",
        "Transformer mean increment (mm)",
        "LSTM increment SD (mm)",
        "Transformer increment SD (mm)",
        "LSTM mean cumulative displacement (mm)",
        "Transformer mean cumulative displacement (mm)",
        "Windows per target",
        "Common origin",
    ]
]


def key(r):
    return tuple(r[k] for k in ["mode", "point", "segment", "origin", "h"])


counts = Counter(key(t) for t in rows)
pairs = Counter(t["jid"] for t in rows)
for t in rows:
    avg = []
    spread = []
    for m in ["GRU-gap", "LSTM", "Transformer"]:
        a = (
            gru[t["point"], t["origin"], t["left"], t["h"]]
            if m == "GRU-gap"
            else [float(v) for k, v in t.items() if k.startswith(m + "_")]
        )
        assert len(a) == 10
        avg.append(st.mean(a))
        spread.append(st.stdev(a))
    place = "Huangyan" if t["mode"] == "actual" else "Chengbei"
    days = (datetime.date.fromisoformat(t["origin"]) - datetime.date.fromisoformat(t["left"])).days
    sec = (
        "Resumed monitoring in Huangyan"
        if place == "Huangyan"
        else (
            "Single-point simulated gap"
            if t["mode"] == "mask"
            else ("Daily monitoring" if days == 1 else "Resumed monitoring")
        )
    )
    per.append(
        [
            place,
            sec,
            t["point"],
            t["segment"],
            t["left"],
            t["origin"],
            days,
            t["h"],
            t["target_date"],
            t["current"],
            t["observed"],
            t["actual"],
            t["PC-STAF"],
            *avg,
            *spread[1:],
            float(t["current"]) + avg[1],
            float(t["current"]) + avg[2],
            counts[key(t)],
            (
                "Yes"
                if t["mode"] == "real" and pairs[t["jid"]] == 2
                else ("No" if t["mode"] == "real" else "")
            ),
        ]
    )
write("forecasts.csv", per)

assert len(rows) == 1156 and all(
    t["r2_rank"] == t["mae_rank"] == t["mse_rank"] == t["rmse_rank"] == t["mape_rank"] == "1"
    for t in met
    if t["scene"] in ("actual", "paired", "mask") and t["model"] == "PC-STAF"
)
assert sum(int(r["lower_and_significant"]) for r in tests if r["h"] == "3") == 39
index = {(x["scene"], x["h"], x["model"]): x for x in met}


def cut(s, h, model):
    return (1 - Dec(index[s, h, "PC-STAF"]["rmse"]) / Dec(index[s, h, model]["rmse"])) * 100


dest = R / "tables"
bundle = {}


# t = label or ISO date, i = count, d = decimal, % = percentage points, p = probability.
def emit(name, head, rows, kinds, alias=None):
    rows = list(rows)
    assert rows and len(head) == len(kinds), (name, head, kinds)
    save_csv(dest / (name + ".csv"), head, rows, kinds)
    bundle[name] = dict(fields=head, types=kinds, records=rows)


def common(name, alias, kinds):
    head, *vals = display[alias]
    emit(name, head, vals, kinds, alias)


common("Model Comparison", "scores.csv", "t" + "i" * 6 + "ti" + "dddd%d" + "i" * 5 + "d" * 6)
common("Paired Tests", "tests.csv", "titdppt")
common("Warning Performance", "warning.csv", "ttdi%%ddddd")
common("Forecast Details", "forecasts.csv", "tttittiit" + "d" * 11 + "it")

# Select the baseline with the lowest unrounded mean RMSE for each scenario and horizon.
reductions = []
for s in sc:
    for h in "13":
        base = index[s, h, "PC-STAF"]
        best = min(
            [x for x in met if x["scene"] == s and x["h"] == h and x["model"] != "PC-STAF"],
            key=lambda x: Dec(x["rmse"]),
        )
        reductions.append(
            [
                sc[s],
                h,
                base["n"],
                base["targets"],
                base["rmse"],
                getm(best["model"]),
                best["rmse"],
                cut(s, h, best["model"]),
                base["rmse_rank"],
                index[s, h, "LSTM"]["rmse"],
                cut(s, h, "LSTM"),
                index[s, h, "Transformer"]["rmse"],
                cut(s, h, "Transformer"),
            ]
        )
emit(
    "RMSE Reductions",
    [
        "Scenario",
        "Horizon (days)",
        "Scored records",
        "Targets",
        "PC-STAF RMSE (mm)",
        "Lowest-RMSE baseline",
        "Baseline RMSE (mm)",
        "Reduction vs. best baseline (%)",
        "PC-STAF RMSE rank",
        "LSTM RMSE (mm)",
        "Reduction vs. LSTM (%)",
        "Transformer RMSE (mm)",
        "Reduction vs. Transformer (%)",
    ],
    reductions,
    "tiiidtd%id%d%",
)

emit(
    "Confidence Intervals",
    [
        "Scenario",
        "Horizon (days)",
        "Model",
        "MAE lower bound (mm)",
        "MAE upper bound (mm)",
        "RMSE lower bound (mm)",
        "RMSE upper bound (mm)",
        "Targets",
        "Origin dates",
        "Points",
    ],
    [[r[0], r[1], r[7], *r[22:26], r[3], r[5], r[6]] for r in write_m[1:] if r[22] != ""],
    "titddddiii",
)
assert len(bundle["Confidence Intervals"]["records"]) == 84
byalarm = {(x["event"], x["model"]): x for x in alarm}
warn = []
for x in sorted([a for a in alarm if a["event"] == "L"], key=lambda a: int(a["F1_rank"])):
    line = [getm(x["model"])]
    for ev in "LR":
        a = byalarm[ev, x["model"]]
        line.extend([100 * Dec(a["fnr"]), 100 * Dec(a["fpr"]), a["lead"] or "—", a["F1"]])
    warn.append(line)
emit(
    "Table S15",
    [
        "Model",
        "Displacement miss rate (%)",
        "Displacement false alarm rate (%)",
        "Displacement lead time (days)",
        "Displacement F1",
        "Rate miss rate (%)",
        "Rate false alarm rate (%)",
        "Rate lead time (days)",
        "Rate F1",
    ],
    warn,
    "t%%dd%%dd",
)
emit(
    "Variation Across Seeds",
    [
        "Scenario",
        "Horizon (days)",
        "Model",
        "Seeds",
        "Increment R² SD",
        "MAE SD (mm)",
        "MSE SD (mm²)",
        "RMSE SD (mm)",
        "MAPE SD (%)",
        "Cumulative R² SD",
    ],
    [
        [
            sc[t["scene"]],
            t["h"],
            getm(t["model"]),
            t["num_seeds"],
            t["r2_sd"],
            t["mae_sd"],
            t["mse_sd"],
            t["rmse_sd"],
            100 * Dec(t["mape_sd"]),
            t["level_r2_sd"],
        ]
        for t in met
        if t["r2_sd"]
    ],
    "titidddd%d",
)

# Express percentage columns on the same scale in both export formats.
for sname, f in [
    ("Chengbei Evaluation", "city"),
    ("Huangyan Forecasts", "hy"),
    ("Site Comparison", "both"),
]:
    src = R / "TwoSites" / "raw" / (f + ".csv")
    with src.open(encoding="utf-8-sig", newline="") as z:
        hd, *body = csv.reader(z)
    emit(sname, hd, body, site_kinds(hd))

raw_names = {
    "seeds": "Metrics by Seed",
    "alarm_seeds": "Warnings by Seed",
    "alarm_cases": "Warning Cases",
    "issued_all": "All Origins",
    "matched": "Scored Forecasts",
}
for stem, name in raw_names.items():
    data = read(stem + ".csv")
    fields = list(data[0])
    text_fields = {
        "event",
        "model",
        "point",
        "anchor",
        "left",
        "mode",
        "origin",
        "target_date",
        "scene",
    }
    int_fields = {
        "jid",
        "id",
        "h",
        "n",
        "targets",
        "mape_n",
        "points",
        "days",
        "seed",
        "segment",
        "event_day",
        "false_alarm",
        "tp",
        "fp",
        "fn",
    }
    if stem == "alarm_cases":
        int_fields.add("lead")
    kinds = "".join(
        "t" if a in text_fields else "i" if a in int_fields else "%" if a == "mape" else "d"
        for a in fields
    )
    lbl = {
        "scene": "Scenario",
        "h": "Horizon (days)",
        "n": "Scored records",
        "targets": "Targets",
        "mape_n": "MAPE targets",
        "days": "Origin dates",
        "points": "Points",
        "model": "Model",
        "seed": "Seed",
        "r2": "Increment R²",
        "mae": "MAE (mm)",
        "mse": "MSE (mm²)",
        "rmse": "RMSE (mm)",
        "mape": "MAPE (%)",
        "level_r2": "Cumulative R²",
        "F1": "F1",
        "event": "Warning criterion",
        "id": "Trajectory ID",
        "point": "Monitoring point",
        "anchor": "Forecast origin",
        "event_day": "First exceedance day",
        "lead": "Lead time (days)",
        "false_alarm": "False alarm",
        "tp": "Hits",
        "fp": "False alarms",
        "fn": "Misses",
        "jid": "Origin ID",
        "segment": "Segment",
        "mode": "Scenario",
        "origin": "Forecast origin",
        "left": "Previous visible date",
        "target_date": "Target date",
        "current": "Displacement at origin (mm)",
        "actual": "Observed increment (mm)",
        "observed": "Observed cumulative displacement (mm)",
        "PC-STAF": "PC-STAF increment (mm)",
    }

    def source_value(a, x):
        if a == "mape":
            return Dec(x) * 100
        if a == "model":
            return getm(x)
        if a == "scene":
            return sc[x]
        if a == "mode":
            return {
                "mask": "Chengbei simulated gaps",
                "real": "Chengbei observed origins",
                "actual": "Resumed monitoring in Huangyan",
            }[x]
        if a == "event":
            return {"L": "Cumulative displacement", "R": "Sustained deformation rate"}[x]
        return x

    emit(
        name,
        [lbl[a] if a in lbl else a.replace("_", " seed ") + " increment (mm)" for a in fields],
        [[source_value(k, row[k]) for k in fields] for row in data],
        kinds,
    )

training = []
for model in ["LSTM", "Transformer"]:
    for row in read("../" + model + "/training.csv"):
        training.append(
            [model]
            + [row[k] for k in ["seed", "epoch", "loss_before_step", "data_loss", "regularizer"]]
        )
emit(
    "Training Loss",
    ["Model", "Seed", "Epoch", "Loss before update", "Data loss", "Regularization term"],
    training,
    "tiiddd",
)


aux = O / "experiments"
items = json.loads((aux / "records.json").read_text(encoding="utf-8-sig"), parse_float=Dec)
assert len(items) == 30
emit(
    "Module Ablation",
    [
        "Horizon (days)",
        "Model variant",
        "Increment R²",
        "MAE (mm)",
        "MSE (mm²)",
        "RMSE (mm)",
        "MAPE (%)",
    ],
    [[r[0], r[2], *r[3:7], 100 * r[7]] for r in items],
    "itdddd%",
)
experiments = {
    "input_ablation": ("Input Ablation", "ttiiidddd%%"),
    "sensitivity": ("Sensitivity", "titttiidddd%id%diiiid"),
    "structural_ablation": ("Structural Ablation", "titttiidddd%id%diiiid"),
    "constraint_effects": ("Constraint Effects", "tttiiiidddiiiiiidd%"),
    "common_origins": ("Common Origins", "titidddttdddddddddddd"),
    "parameter_ranges": ("Parameter Ranges", "titdddddd%%"),
    "shap_backgrounds": ("Grouped SHAP", "tiittttd%dii"),
    "calibration": ("Interval Calibration", "i%iiiittttidd%"),
    "coverage": ("Interval Coverage", "ti%iiiidd%%%d"),
    "intervals": ("Prediction Intervals", "ti%ititttiidddddddddddiii"),
}
for stem, (name, kinds) in experiments.items():
    with (aux / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        head, *body = csv.reader(f)
    emit(name, head, body, kinds)
assert len(bundle) == 28


def num(v, kind):
    if v == "" or v is None:
        return None
    if kind == "t" or v == "—":
        return v
    return int(v) if kind == "i" else float(v)


# Optional numeric export.
if "--numeric" in sys.argv:
    blob = {
        key: dict(
            fields=t["fields"],
            types=t["types"],
            records=[[num(v, k) for v, k in zip(r, t["types"])] for r in t["records"]],
        )
        for key, t in bundle.items()
    }
    (R / "numeric.json").write_text(
        json.dumps(blob, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
        encoding="utf-8",
    )
print(len(bundle), "tables,", sum(len(q["records"]) for q in bundle.values()), "rows.", dest)
