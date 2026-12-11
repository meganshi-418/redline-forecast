"""Leakage test: features at time t must not change if everything after t is erased.

Run: python -m pytest -q
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import features as F

ROOT = Path(__file__).resolve().parents[1]
LABEL_COLS = {"truth", "wait"}


@pytest.fixture(scope="module")
def day_data():
    t = pd.read_parquet(ROOT / "data" / "nb_trips.parquet")
    F._init(F.train_stats(t))
    day = pd.Timestamp("2025-04-29")  # includes a real disruption (07:20-08:56)
    return day, t[t.service_date == day].copy()


@pytest.mark.parametrize("cut_hhmm", ["07:45", "12:00", "21:30"])
def test_features_ignore_the_future(day_data, cut_hhmm):
    day, x = day_data
    cut = pd.Timestamp(f"{day.date()} {cut_hhmm}").tz_localize("America/New_York").timestamp()
    full = pd.DataFrame(F.one_day((day, x)))
    trunc = x.copy()
    cols = [c for c in trunc.columns if c.startswith("dep_")] + ["arr_kendall"]
    for c in cols:
        trunc.loc[trunc[c] > cut, c] = np.nan  # the future has not happened yet
    part = pd.DataFrame(F.one_day((day, trunc, x)))  # labels from the full day, features from the past only
    t0 = day.tz_localize("America/New_York").timestamp()
    before = full[t0 + 60 * full.minute <= cut].set_index("minute")
    part = part.set_index("minute").reindex(before.index)
    feat_cols = [c for c in before.columns if c not in LABEL_COLS and c != "service_date"]
    assert len(before) > 60
    pd.testing.assert_frame_equal(before[feat_cols], part[feat_cols], check_dtype=False)
