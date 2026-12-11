"""Replay the forecaster at a past moment: "It is <date> <time>, I'll be on the DTX
northbound platform in 5 minutes. When will I reach Kendall/MIT?"

Usage:
    python -m src.predict 2026-11-28 21:15
Only events recorded up to that moment are used for the prediction; the actual outcome is shown
afterwards for comparison. (A live version would read the same features from the MBTA V3 API.)

Bad input (malformed date/time, outside service hours 06:00-00:29, a date without data or
without northbound service, missing model files) is rejected with a clear message, exit code 2.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import features as F

ROOT = Path(__file__).resolve().parents[1]


class InputError(ValueError):
    """Raised for invalid or unsupported requests."""


def parse_moment(date_s: str, time_s: str) -> tuple[pd.Timestamp, int]:
    try:
        day = pd.Timestamp(pd.to_datetime(date_s, format="%Y-%m-%d"))
    except (ValueError, TypeError):
        raise InputError(f"date must look like 2026-11-28, got {date_s!r}")
    try:
        hh, mm = (int(v) for v in time_s.split(":"))
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError
    except ValueError:
        raise InputError(f"time must look like 21:15 (24-hour clock), got {time_s!r}")
    minute = hh * 60 + mm
    if minute < 30:  # 00:00-00:29 belongs to the previous service day
        day, minute = day - pd.Timedelta(days=1), minute + 1440
    if not 360 <= minute < 1470:
        raise InputError("outside the supported window 06:00-00:29 (first trains / end of service)")
    return day, minute


def load_day(day: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = ROOT / "data" / "nb_trips.parquet"
    if not path.exists():
        raise InputError("data/nb_trips.parquet missing: run `python -m src.download` and `python -m src.trips`")
    t = pd.read_parquet(path)
    lo, hi = t.service_date.min().date(), t.service_date.max().date()
    if not lo <= day.date() <= hi:
        raise InputError(f"no data for {day.date()}; available {lo} .. {hi}")
    x = t[t.service_date == day]
    if not x.reached_kendall.any():
        raise InputError(f"no northbound DTX->Kendall service recorded on {day.date()} (shutdown or data outage)")
    return t, x


def predict(date_s: str, time_s: str) -> dict:
    day, minute = parse_moment(date_s, time_s)
    t, x = load_day(day)
    mpath = ROOT / "models" / "gradient_boosting.joblib"
    if not mpath.exists():
        raise InputError("models/gradient_boosting.joblib missing: run `python -m src.train_eval`")
    bundle = joblib.load(mpath)
    F._init(F.train_stats(t))
    cut = day.tz_localize("America/New_York").timestamp() + 60 * minute
    past = x.copy()
    cols = [c for c in past.columns if c.startswith("dep_")] + ["arr_kendall"]
    for c in cols:
        past.loc[past[c] > cut, c] = np.nan  # hide the future from the features
    rows = pd.DataFrame(F.one_day((day, past, x)))
    row = rows[rows.minute == minute]
    if row.empty:
        raise InputError("no later train reached Kendall that service day (end of service)")
    X = row[bundle["features"]]
    pred = float(bundle["model"].predict(X)[0])
    upper = float(bundle["upper"].predict(X)[0] + bundle["upper_shift"])
    r = row.iloc[0]
    return {"predicted_min": pred / 60, "upper90_min": max(upper, pred) / 60,
            "countdown_rule_min": float(r.rule_countdown) / 60, "actual_min": float(r.truth) / 60,
            "visible_trains": int(r.n_upstream)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Replay the DTX -> Kendall forecaster at a past moment.")
    ap.add_argument("date", help="service date, e.g. 2026-11-28")
    ap.add_argument("time", help="local time you check your phone, e.g. 21:15")
    a = ap.parse_args(argv)
    try:
        r = predict(a.date, a.time)
    except InputError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(f"At {a.date} {a.time}, reaching the platform at +5 min:")
    print(f"  model:          {r['predicted_min']:.1f} min to Kendall (90% within {r['upper90_min']:.1f} min)")
    print(f"  countdown rule: {r['countdown_rule_min']:.1f} min")
    print(f"  what happened:  {r['actual_min']:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
