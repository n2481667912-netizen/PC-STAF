"""Prepare the Chengbei observations and simulated gaps for each forecast origin."""

from pathlib import Path
from functools import lru_cache
from datetime import date, timedelta
import sys
import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1]
RAW = STUDY / "input"
sys.path.insert(0, str(STUDY.parent / "PC-STAF"))
from pcstaf.fitting import robust_state
import response as M


def csv(f):
    return pd.read_csv(f, encoding="utf-8-sig", float_precision="round_trip", keep_default_na=False)


def day(t, g):
    return (date.fromisoformat(t) + timedelta(days=int(g))).isoformat()


def tasks():
    x = (
        csv(RAW / "origins.csv")
        .rename(columns={"scene": "kind", "gap_days": "gap"})
        .assign(cohort="city")
    )
    assert len(x) == 780 and x.jid.is_unique and (x.kind == "real").sum() == 186
    return x.to_dict("records")


@lru_cache(None)
def db():
    x = csv(RAW / "rear.csv")
    assert len(x) == 377 and not x.duplicated(["point", "date"]).any()
    return x.sort_values(["point", "segment", "date"]).reset_index(drop=True)


@lru_cache(None)
def dates():
    days = csv(STUDY / "reports.csv").date.tolist()
    assert len(days) == 94 and days == sorted(set(days))
    return days


def inputs(a):
    p, s, l, t = [a[k] for k in ["point", "segment", "start", "origin"]]
    data = db()
    x = data[data.date <= t]
    if a["kind"] == "mask":
        x = x[~((x.point == p) & (x.date > l) & (x.date < t))]
    kw = dict(
        report_dates=[d for d in dates() if d < t], complete_through=day(t, -1), batch_ready=True
    )
    own = x[(x.point == p) & (x.segment == s)].sort_values("date")
    assert list(own.date.iloc[-2:]) == [l, t] and x.date.max() == t and day(l, a["gap"]) == t
    ds = tuple(own.date.iloc[-8:])
    assert "|".join(ds) == a["dates"]
    assert len(ds) == 8
    return x, own, ds, own.value.iloc[-8:].to_numpy(dtype=float), kw


def fit(a):
    x, own, ds, y, kw = inputs(a)
    state, retry = robust_state(ds, y, M.FIT_N)
    pars = np.array([[e["tau"], e["q"], e["r"], *e["state"]] for e in state["experts"]])
    assert np.array_equal(pars[:, 0], M.TAUS)
    assert np.all(np.isfinite(pars))
    return dict(
        jid=a["jid"], dates="|".join(ds), values=list(y), retry=bool(retry), pars=pars.tolist()
    )
