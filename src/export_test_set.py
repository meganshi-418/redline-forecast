"""Write the held-out test quarter (Sep-Nov 2026) as a small file committed to the repo.

It holds, for every test minute, the model's input features, the two rule baselines and the true outcome,
so the final scores can be re-checked with `python -m src.evaluate` without downloading the raw MBTA data.
Usage:  python -m src.export_test_set   (after src.features)  ->  eval/test_set.parquet
"""
from __future__ import annotations

import pandas as pd

from .train_eval import FEATURES, ROOT, VAL_END

KEEP = ["service_date", "minute", "truth", "disruption", "rule_half_headway"]


def main() -> None:
    d = pd.read_parquet(ROOT / "data" / "samples.parquet")
    te = d.loc[d.service_date > VAL_END, KEEP + [c for c in FEATURES if c not in KEEP]].reset_index(drop=True)
    out = ROOT / "eval" / "test_set.parquet"
    out.parent.mkdir(exist_ok=True)
    te.to_parquet(out, index=False, compression="zstd")
    print(f"{len(te):,} test minutes over {te.service_date.nunique()} days -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
