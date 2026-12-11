"""Feasibility check (no ML yet): with a 5-minute lead, how good are non-AI rules,
overall vs evenings / weekends (the user's use case)?

Sample: every minute 05:30-24:30 of each service day. At time t the user checks; they reach
the DTX northbound platform at t+5 min. Truth = arrival at Kendall of the first train that
departs DTX after t+5 and actually reaches Kendall, minus (t+5).
Rules fitted on 2025-01..2026-08; scored on 2026-09-01..2026-11-30.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
H = 5 * 60
TEST_START = pd.Timestamp("2026-09-01")
STOPS = ["braintree", "quincy_adams", "quincy_center", "wollaston", "north_quincy", "jfk_brn",
         "ashmont", "shawmut", "fields_corner", "savin_hill", "jfk_ash",
         "andrew", "broadway", "south_station", "dtx"]  # positions upstream of / at DTX


def main():
    t = pd.read_parquet(ROOT / "data" / "trips_dtx_kendall.parquet")
    cols = [f"dep_{s}" for s in STOPS]
    train = t[t.service_date < TEST_START]
    rem = np.array([(train.dep_dtx - train[c]).median() for c in cols])  # typical time to leave DTX
    ride = train.ride_s.median()

    rows = []
    for day, x in t.groupby("service_date"):
        x = x.sort_values("dep_dtx")
        dep, arr = x.dep_dtx.to_numpy(), x.arr_kendall.to_numpy()
        M = x[cols].to_numpy()
        sched = x.sched_hw.fillna(x.sched_hw.median()).fillna(480).to_numpy()
        t0 = pd.Timestamp(day).tz_localize("America/New_York").timestamp()
        for minute in range(330, 24 * 60 + 30):
            ts = t0 + 60 * minute
            ta = ts + H
            i = np.searchsorted(dep, ta, side="right")
            if i >= len(dep):
                continue
            c = slice(max(0, i - 2), min(len(dep), i + 10))
            Mm = np.where(M[c] <= ts, M[c], -np.inf)
            j = Mm.argmax(axis=1)
            known = np.isfinite(Mm.max(axis=1))
            proj = np.where(known, Mm[np.arange(len(j)), j] + rem[j], np.nan)
            later = proj[(proj > ta)]
            truth = arr[i] - ta
            rows.append((day, minute, truth, dep[i] - ta,
                         (later.min() - ta + ride) if len(later) else np.nan, sched[i] / 2 + ride))
    df = pd.DataFrame(rows, columns=["day", "minute", "truth", "wait", "countdown", "half"])
    df["countdown"] = df.countdown.fillna(df.half)
    df["weekend"] = df.day.dt.day_of_week >= 5
    df["segment"] = np.select([df.weekend, df.minute >= 18 * 60], ["weekend", "weekday evening 18-24:30"],
                              "weekday day 5:30-18")
    df["test"] = df.day >= TEST_START
    # historical median by (segment, hour) as a third rule
    df["hour"] = df.minute // 60
    med = df[~df.test].groupby(["weekend", "hour"]).truth.median()
    df["hist"] = df.set_index(["weekend", "hour"]).index.map(med).to_numpy()
    df.to_parquet(ROOT / "data" / "feasibility_samples.parquet", index=False)

    te = df[df.test]
    print(f"test: {te.day.nunique()} days, {len(te):,} samples | truth in minutes")
    for seg, s in [("ALL", te)] + list(te.groupby("segment")):
        tr = s.truth / 60
        line = f"{seg:26s} n={len(s):6,d} median {tr.median():4.1f} p90 {tr.quantile(.9):5.1f} p99 {tr.quantile(.99):5.1f} |"
        for r in ("half", "hist", "countdown"):
            e = (s[r] - s.truth).abs() / 60
            line += f" {r} {e.mean():4.2f} ({100 * (e > 3).mean():4.1f}% >3m) |"
        print(line)
    big = te.truth > 30 * 60
    print(f"\nsamples with truth > 30 min (disruption-level): {100 * big.mean():.2f}% of test minutes, "
          f"on {te[big].day.nunique()} days; countdown MAE there {((te[big].countdown - te[big].truth).abs() / 60).mean():.1f} min")
    al = df.truth > 30 * 60
    print(f"whole period: {100 * al.mean():.2f}% of minutes, {df[al].day.nunique()} of {df.day.nunique()} days")


if __name__ == "__main__":
    main()
