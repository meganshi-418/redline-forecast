"""Build a per-trip table for northbound Red Line trains: Downtown Crossing -> Kendall/MIT.

For each trip that served both stops on a service date:
  dep_dtx      departure from Downtown Crossing (epoch s) = stop_timestamp + dwell
  arr_kendall  arrival at Kendall/MIT (epoch s)
  dep_<stop>   departure from each upstream / intermediate northbound stop (for train positions)
Usage:  python -m src.trips   ->  data/nb_trips.parquet (all northbound trips, flag reached_kendall)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DTX, KENDALL = "70078", "70072"  # northbound platforms

# northbound stop_ids, south -> north (trunk + both branches); names for readability
NB_STOPS = {
    "70094": "ashmont", "70092": "shawmut", "70090": "fields_corner", "70088": "savin_hill",
    "70105": "braintree", "Braintree-01": "braintree", "Braintree-02": "braintree", "70104": "quincy_adams", "70102": "quincy_center", "70100": "wollaston",
    "70098": "north_quincy", "70086": "jfk_ash", "70096": "jfk_brn",
    "70084": "andrew", "70082": "broadway", "70080": "south_station", "70078": "dtx",
    "70076": "park", "70074": "charles", "70072": "kendall",
}


def build() -> pd.DataFrame:
    out, skipped = [], []
    for f in sorted((ROOT / "data" / "red").glob("*.parquet")):
        d = pd.read_parquet(f)
        d = d[d.stop_id.isin(NB_STOPS)].copy()
        if d.empty:
            continue
        d["dep"] = d.stop_timestamp + d.dwell_time_seconds.fillna(0)
        d["stop"] = "dep_" + d.stop_id.map(NB_STOPS)
        wide = d.pivot_table(index="trip_id", columns="stop", values="dep", aggfunc="min")
        if "dep_dtx" not in wide or "70072" not in set(d.stop_id):
            skipped.append(f.stem)
            continue
        arr = d[d.stop_id == KENDALL].groupby("trip_id").stop_timestamp.min().rename("arr_kendall")
        meta = d.groupby("trip_id").agg(branch=("branch_route_id", "first"),
                                        sched_hw=("scheduled_headway_trunk", "median"))
        t = wide.join(arr).join(meta).reset_index()
        # keep EVERY northbound trip (also ones that never reach Kendall, e.g. short-turned during
        # a disruption): their positions are real-time information. Whether a trip reaches Kendall
        # is only known afterwards, so it may be used for labels but never for features.
        t["reached_kendall"] = t.arr_kendall.notna() & t.dep_dtx.notna() & (t.arr_kendall > t.dep_dtx)
        t["service_date"] = pd.Timestamp(f.stem)
        out.append(t)
    if skipped:
        print(f"No northbound DTX->Kendall service recorded on {len(skipped)} dates: {skipped}")
    trips = pd.concat(out, ignore_index=True).sort_values(["service_date", "trip_id"]).reset_index(drop=True)
    trips["ride_s"] = (trips.arr_kendall - trips.dep_dtx).where(trips.reached_kendall)
    return trips


if __name__ == "__main__":
    t = build()
    t.to_parquet(ROOT / "data" / "nb_trips.parquet", index=False)
    print(f"{len(t):,} northbound trips over {t.service_date.nunique()} service dates; "
          f"{t.reached_kendall.sum():,} went DTX -> Kendall")
