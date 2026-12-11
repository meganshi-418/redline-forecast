# Red Line forecaster: Downtown Crossing → Kendall/MIT

Predicts, **5 minutes before I reach the northbound platform at Downtown Crossing**, the total time (wait + ride) until I arrive at Kendall/MIT, plus a 90% upper bound. Compared against three non-AI rules on a held-out test quarter (Sep–Nov 2026).

**Webpage (write-up, results, limitations):** https://meganshi-418.github.io/redline-forecast/

| Test, Sep–Nov 2026 | MAE all (min) | MAE evenings + weekends | Off by > 3 min |
|---|---|---|---|
| Half the scheduled headway | 2.72 | 2.87 | 26.9% |
| Historical median | 2.70 | 2.87 | 28.0% |
| Countdown rule (best non-AI) | 2.37 | 2.48 | 21.1% |
| Ridge regression | 2.25 | 2.38 | 19.9% |
| **Gradient boosting** | **1.99** | **2.07** | **17.1%** |

## Quick check: re-score the test set (no download, about 10 seconds)

The held-out test quarter and the trained model are committed, so the final scores can be checked directly:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.evaluate
```

This loads `eval/test_set.parquet` (99,849 test minutes: input features, rule baselines, true outcome) and
`models/gradient_boosting.joblib`, prints MAE, error in my use case, disruption error, share off by > 3 min and the
90% upper bound's late rate, and confirms they match `results/metrics.json`. Ridge regression and the historical
median need the training data, so they are reproduced by the full pipeline below.

## Reproduce every number and figure from raw data

Tested with Python 3.13; needs about 1 GB of disk. No API keys are needed: both data sources are public.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.download          # MBTA LAMP daily files, Red Line rows only -> data/red/ (698 days, ~120 MB)
python -m src.trips             # one row per northbound trip -> data/nb_trips.parquet
python -m src.weather           # hourly Boston weather (used only in the ablation) -> data/weather_hourly.csv
python -m src.features          # one example per minute, 06:00-00:29 -> data/samples.parquet (730,404 rows)
python -m src.train_eval        # model selection on validation, final test scoring
python -m src.alert             # pre-registered disruption-classifier attempt
python -m src.export_test_set   # writes eval/test_set.parquet for the quick check
python -m pytest -q             # 14 tests: leakage guarantee, CLI error handling, published scores
```

Outputs:

- `results/metrics.json` and `docs/data/results.js`: every number and chart on the webpage. The page renders from `results.js`, so re-running updates it.
- `results/alert.json` and `docs/data/alert.js`: the disruption-classifier attempt.
- `results/test_predictions.csv.gz`: every test-minute prediction from every method.
- `models/gradient_boosting.joblib`: the final model (committed; recreated by `src.train_eval`).
- `eval/test_set.parquet`: the held-out test quarter (committed; recreated by `src.export_test_set`).

Random seeds are fixed. Tiny differences in the last decimal may appear across scikit-learn versions; the versions used are pinned in `requirements.txt`.

To view the page locally: `python -m http.server -d docs 8000`, then open http://localhost:8000.

## Try the forecaster at a past moment

```bash
python -m src.predict 2026-11-28 21:15
```

This hides every event after the given time, builds the features, and prints the model's estimate, its 90% upper bound, the countdown rule, and what actually happened. Bad input (malformed date or time, outside 06:00–00:29, a day without data or service) gives a clear message and exit code 2. Times after midnight belong to the previous service day.

## Design in brief

- **Label**: from *t* + 5 min, time until the first train that departs DTX afterwards *and actually reaches Kendall* arrives there.
- **Features** use only events recorded up to *t*: positions of all northbound trains, how long each has been stationary, recent headways at DTX, recent DTX→Kendall ride times, scheduled headway, time of day, and day type. `tests/test_no_leakage.py` enforces this by truncating the day and requiring identical features.
- **Splits by date**: train Jan 2025–May 2026, validation Jun–Aug 2026 (all choices), test Sep–Nov 2026 (scored once after re-fitting on train + validation).
- **Excluded**: 16 planned-shutdown days and 23 days with empty or incomplete MBTA files (the pipeline prints which days it skips).
- **Disruption** = actual wait > max(2 × scheduled headway, 15 min). These minutes are kept and reported separately.

## Layout

```
src/download.py    data download (retries, reports unpublished days)
src/trips.py       trip table, shutdown-day detection
src/weather.py     Open-Meteo hourly weather
src/features.py    causal per-minute features and labels
src/train_eval.py  baselines, model search, calibration, test evaluation, page data
src/alert.py       pre-registered disruption classifier
src/predict.py     replay CLI with input validation
src/evaluate.py    re-score the committed model on the committed test set
src/export_test_set.py  write eval/test_set.parquet
src/feasibility.py early feasibility check on the trip table
tests/             leakage, error-handling and published-score tests
eval/              held-out test set
models/            trained model
docs/              the webpage (GitHub Pages)
```

## Data sources and licenses

- MBTA LAMP subway performance data, https://performancedata.mbta.com/, published by the MBTA as open data.
- Open-Meteo Historical Weather API (ERA5), https://open-meteo.com/, CC BY 4.0.

Built with the help of an AI coding agent (Claude Code). See the webpage for what was decided by me and what was checked.
