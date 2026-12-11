"""Build one sample per minute (06:00-24:30) with real-time features and the true outcome.

Scenario: at time t you check your phone in a restaurant near Downtown Crossing; you will reach
the northbound platform at t + 5 min. Predict the total time until you arrive at Kendall/MIT.

No-leakage rules
  * features use only events with timestamp <= t (train positions, past departures/arrivals)
  * whether a train will reach Kendall is NOT known at t: positions come from all northbound trips
  * typical travel times and scheduled headways are medians from the TRAIN period only
Usage:  python -m src.features  ->  data/samples.parquet
"""
from __future__ import annotations

from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = Path(__file__).resolve().parents[1]
LEAD = 5 * 60
TRAIN_END = pd.Timestamp("2026-05-31")  # statistics below come from service dates <= this
UPSTREAM = ["braintree", "quincy_adams", "quincy_center", "wollaston", "north_quincy", "jfk_brn",
            "ashmont", "shawmut", "fields_corner", "savin_hill", "jfk_ash",
            "andrew", "broadway", "south_station"]
TRUNK = ["andrew", "broadway", "south_station"]
ALL = UPSTREAM + ["dtx", "park", "charles", "kendall"]
HOLIDAYS = set(USFederalHolidayCalendar().holidays("2024-01-01", "2027-12-31").date)


def day_type(ts: pd.Timestamp) -> int:
    """0 weekday, 1 Saturday, 2 Sunday/holiday (MBTA runs Sunday service on most holidays)."""
    if ts.date() in HOLIDAYS or ts.day_of_week == 6:
        return 2
    return 1 if ts.day_of_week == 5 else 0


def train_stats(t: pd.DataFrame) -> dict:
    tr = t[(t.service_date <= TRAIN_END) & t.reached_kendall]
    rem = np.array([(tr.dep_dtx - tr[f"dep_{s}"]).median() for s in UPSTREAM])
    dt = tr.service_date.map(day_type)
    local = pd.to_datetime(tr.dep_dtx, unit="s", utc=True).dt.tz_convert("America/New_York")
    mins = (local - local.dt.normalize()).dt.total_seconds() // 60
    mins = np.where(mins < 180, mins + 1440, mins)  # after-midnight trips belong to the service day
    sched = tr.assign(dt=dt.values, b=(mins // 15).astype(int)).groupby(["dt", "b"]).sched_hw.median()
    return {"rem": rem, "ride": float(tr.ride_s.median()), "sched": sched.to_dict()}


S: dict = {}


def _init(stats):
    S.update(stats)


def one_day(args):
    """Rows for one service day. `x` = what is observable (features); `lab` = outcomes (labels).
    They are the same frame in production; the leakage test passes a truncated `x`."""
    day, x = args[0], args[1]
    lab_x = args[2] if len(args) > 2 else x
    dt = day_type(day)
    stops = [f"dep_{s}" for s in ALL]
    M = x[stops].to_numpy(dtype=float)
    arr = x.arr_kendall.to_numpy(dtype=float)
    dtx = x.dep_dtx.to_numpy(dtype=float)
    nU = len(UPSTREAM)
    L = lab_x[lab_x.reached_kendall].sort_values("dep_dtx")
    lab_dep, lab_arr = L.dep_dtx.to_numpy(dtype=float), L.arr_kendall.to_numpy(dtype=float)
    dtx_sorted = np.sort(dtx[~np.isnan(dtx)])
    arr_sorted = np.sort(arr[~np.isnan(arr)])
    done = ~np.isnan(arr) & ~np.isnan(dtx)
    ride_by_arr = sorted(zip(arr[done], arr[done] - dtx[done]))
    ride_arr_t = np.array([a for a, _ in ride_by_arr])
    ride_vals = np.array([r for _, r in ride_by_arr])
    t0 = day.tz_localize("America/New_York").timestamp()
    rows = []
    for minute in range(360, 1470):
        ts = t0 + 60 * minute
        ta = ts + LEAD
        i = np.searchsorted(lab_dep, ta, side="right")
        if i >= len(lab_dep):
            break
        sched = S["sched"].get((dt, min(minute // 15, 97)), np.nan)
        r = {"service_date": day, "minute": minute, "day_type": dt, "dow": day.day_of_week,
             "month": day.month, "holiday": int(day.date() in HOLIDAYS), "sched_hw": sched,
             "truth": lab_arr[i] - ta, "wait": lab_dep[i] - ta}
        # --- trains approaching DTX (seen upstream, not yet departed DTX or beyond)
        # a train counts as visible once it has >= 2 recorded events by time t (a single record
        # may be a terminal "ghost" trip, which you cannot tell apart in real time)
        act = (M <= ts).sum(axis=1) >= 2
        Mm = np.where(M[act] <= ts, M[act], -np.inf)
        last = Mm.argmax(axis=1)
        up = last < nU
        Mu, lu = Mm[up], last[up]
        age = ts - Mu[np.arange(len(lu)), lu]
        proj = Mu[np.arange(len(lu)), lu] + S["rem"][lu]
        keep = age < 3600  # ignore stale records (train lost from tracking)
        proj, age, lu = proj[keep], age[keep], lu[keep]
        order = np.argsort(proj)
        proj, age, lu = proj[order], age[order], lu[order]
        later = proj > ta
        for k in range(3):
            if k < later.sum():
                j = np.where(later)[0][k]
                r[f"next{k+1}_eta"] = proj[j] - ta
                r[f"next{k+1}_age"] = age[j]
                r[f"next{k+1}_rem"] = S["rem"][lu[j]]
            else:
                r[f"next{k+1}_eta"] = r[f"next{k+1}_age"] = r[f"next{k+1}_rem"] = np.nan
        r["n_before_me"] = int((~later).sum())  # visible trains projected to leave before I arrive
        r["n_upstream"] = len(proj)
        r["n_trunk"] = int(np.isin(lu, [UPSTREAM.index(s) for s in TRUNK]).sum())
        r["max_age_upstream"] = float(age.max()) if len(age) else np.nan
        # --- recent DTX departures / Kendall arrivals (all trains)
        k1 = np.searchsorted(dtx_sorted, ts, side="right")
        past = dtx_sorted[max(0, k1 - 4):k1]
        r["since_last_dtx"] = ts - past[-1] if len(past) else np.nan
        hw = np.diff(past)[::-1]
        for k in range(3):
            r[f"hw{k+1}"] = hw[k] if k < len(hw) else np.nan
        k2 = np.searchsorted(arr_sorted, ts, side="right")
        r["since_last_kendall"] = ts - arr_sorted[k2 - 1] if k2 else np.nan
        r["dtx_dep_30m"] = int(k1 - np.searchsorted(dtx_sorted, ts - 1800))
        r["kendall_arr_30m"] = int(k2 - np.searchsorted(arr_sorted, ts - 1800))
        between = (dtx <= ts) & ~(arr <= ts) & (dtx > ts - 3600)  # left DTX, not (yet) at Kendall
        r["n_between"] = int(between.sum())
        r["max_age_between"] = float((ts - dtx[between]).max()) if between.any() else 0.0
        k3 = np.searchsorted(ride_arr_t, ts, side="right")
        rr = ride_vals[max(0, k3 - 3):k3]
        r["recent_ride"] = float(np.median(rr)) if len(rr) else np.nan
        # --- non-AI rule: next visible train's projected departure + typical ride
        fallback = (sched if not np.isnan(sched) else 600) / 2 + S["ride"]
        r["rule_countdown"] = r["next1_eta"] + S["ride"] if not np.isnan(r["next1_eta"]) else fallback
        r["rule_half_headway"] = fallback
        rows.append(r)
    return rows


def main():
    t = pd.read_parquet(ROOT / "data" / "nb_trips.parquet")
    stops = [f"dep_{s}" for s in ALL]
    stats = train_stats(t)
    with Pool(initializer=_init, initargs=(stats,)) as p:
        parts = p.map(one_day, list(t.groupby("service_date")), chunksize=8)
    df = pd.DataFrame([r for part in parts for r in part])
    w = pd.read_csv(ROOT / "data" / "weather_hourly.csv", parse_dates=["time"])
    df["hour_time"] = df.service_date + pd.to_timedelta(df.minute // 60, unit="h")
    df = df.merge(w.rename(columns={"time": "hour_time"}), on="hour_time", how="left").drop(columns="hour_time")
    df["disruption"] = (df.wait > np.maximum(2 * df.sched_hw.fillna(600), 900)).astype(int)
    df.to_parquet(ROOT / "data" / "samples.parquet", index=False)
    print(f"{len(df):,} samples, {df.service_date.nunique()} days; disruption minutes {100 * df.disruption.mean():.2f}%")
    print(df.isna().mean().round(3)[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
