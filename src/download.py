"""Download MBTA LAMP daily subway performance files and keep only Red Line rows.

Source: https://performancedata.mbta.com/ (MBTA LAMP, subway-on-time-performance-v1)
Usage:  python -m src.download [START] [END]     (defaults: 2025-01-01 2026-11-30)
Output: data/red/YYYY-MM-DD.parquet (one per service date, Red Line only)
"""
from __future__ import annotations

import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "red"
INDEX = "https://performancedata.mbta.com/lamp/subway-on-time-performance-v1/index.csv"
KEEP = ["service_date", "trip_id", "route_id", "branch_route_id", "direction_id", "stop_id", "parent_station",
        "stop_sequence", "vehicle_id", "move_timestamp", "stop_timestamp", "dwell_time_seconds",
        "travel_time_seconds", "headway_trunk_seconds", "headway_branch_seconds",
        "scheduled_headway_trunk", "scheduled_travel_time", "start_time"]


def fetch(url: str, retries: int = 4) -> bytes:
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            if attempt == retries:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(2 ** attempt)
    raise AssertionError


def one(date: str, url: str) -> tuple[str, int]:
    dest = OUT / f"{date}.parquet"
    if dest.exists():
        return date, -1
    d = pd.read_parquet(io.BytesIO(fetch(url)))
    d = d[d["route_id"] == "Red"][[c for c in KEEP if c in d.columns]]
    d.to_parquet(dest, index=False)
    return date, len(d)


def main(start: str = "2025-01-01", end: str = "2026-11-30") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(io.BytesIO(fetch(INDEX)))
    idx = idx[(idx.service_date >= start) & (idx.service_date <= end)]
    expected = pd.date_range(start, end).strftime("%Y-%m-%d")
    missing = sorted(set(expected) - set(idx.service_date))
    if missing:
        print(f"Not published by MBTA ({len(missing)}): {missing}")
    failed = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(one, r.service_date, r.file_url): r.service_date for r in idx.itertuples()}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:  # keep going; report at the end
                failed.append((futs[f], str(e)))
            if n % 100 == 0:
                print(f"  {n}/{len(futs)} done")
    print(f"Done: {len(list(OUT.glob('*.parquet')))} files in {OUT}")
    if failed:
        print(f"FAILED ({len(failed)}): {failed}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
