"""Re-score the saved model on the committed test set, with no download and no training.

Usage:  python -m src.evaluate
Reads eval/test_set.parquet and models/gradient_boosting.joblib, prints the test-set numbers shown on the
webpage for the model and the two rule baselines that need no training data, and checks them against
results/metrics.json. Ridge regression and the historical median need the training data: run src.train_eval.
"""
from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import pandas as pd

from .train_eval import ROOT, segments, summary


def main() -> int:
    te = pd.read_parquet(ROOT / "eval" / "test_set.parquet")
    bundle = joblib.load(ROOT / "models" / "gradient_boosting.joblib")
    X = te[bundle["features"]]
    preds = {"Half the scheduled headway": te.rule_half_headway.to_numpy(),
             "Countdown rule": te.rule_countdown.to_numpy(),
             "Gradient boosting": bundle["model"].predict(X)}
    upper = bundle["upper"].predict(X) + bundle["upper_shift"]
    mine = (segments(te) != "weekday daytime").to_numpy()
    dis = te.disruption.to_numpy() == 1
    y = te.truth.to_numpy()

    published = json.loads((ROOT / "results" / "metrics.json").read_text())["test"]
    print(f"Test set: {len(te):,} minutes, {te.service_date.nunique()} days "
          f"({te.service_date.min():%Y-%m-%d} to {te.service_date.max():%Y-%m-%d})\n")
    print(f"{'Method':28s} {'MAE all':>8s} {'my use case':>12s} {'normal':>8s} {'disruption':>11s} {'off >3 min':>11s}   published MAE")
    ok = True
    for name, p in preds.items():
        a, u, n, d = summary(y, p), summary(y[mine], p[mine]), summary(y[~dis], p[~dis]), summary(y[dis], p[dis])
        pub = published[name]["all"]["MAE_min"]
        ok &= abs(a["MAE_min"] - pub) < 0.005
        print(f"{name:28s} {a['MAE_min']:8.2f} {u['MAE_min']:12.2f} {n['MAE_min']:8.2f} {d['MAE_min']:11.1f} "
              f"{a['pct_off_by_3min']:10.1f}%   {pub:.2f}")
    late = y > upper
    print(f"\n90% upper bound (model): late {100 * late.mean():.1f}% of minutes "
          f"(my use case {100 * late[mine].mean():.1f}%, disruptions {100 * late[dis].mean():.0f}%), "
          f"average bound {np.mean(upper) / 60:.1f} min")
    print("\nMatches results/metrics.json." if ok else "\nDOES NOT match results/metrics.json (see above).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
