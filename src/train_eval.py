"""Train, select and evaluate models for DTX -> Kendall total-time prediction (5-min lead).

Splits by service date (chronological):
  train       2025-01-01 .. 2026-05-31
  validation  2026-06-01 .. 2026-08-31   (model / hyper-parameter choice, interval calibration)
  test        2026-09-01 .. 2026-11-30   (scored once, after re-fitting on train + validation)
Usage:  python -m src.train_eval  ->  results/metrics.json, docs/data/results.js, models/
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 0
TRAIN_END, VAL_END = pd.Timestamp("2026-05-31"), pd.Timestamp("2026-08-31")
CALENDAR = ["minute", "day_type", "dow", "month", "holiday", "sched_hw"]
WEATHER = ["temp_c", "precip_mm", "snow_cm", "wind_kmh"]
REALTIME = ["next1_eta", "next1_age", "next1_rem", "next2_eta", "next2_age", "next2_rem",
            "next3_eta", "next3_age", "next3_rem", "n_before_me", "n_upstream", "n_trunk", "max_age_upstream",
            "since_last_dtx", "hw1", "hw2", "hw3", "since_last_kendall", "dtx_dep_30m", "kendall_arr_30m",
            "n_between", "max_age_between", "recent_ride", "rule_countdown"]
# Weather was dropped after validation: "No weather" had val MAE 2.019 vs 2.023 with weather
# (first run, 2026-12-10). It stays in the ablation table so the comparison is reported.
FEATURES = CALENDAR + REALTIME
FEATURE_SETS = {"Calendar + real-time (chosen)": FEATURES, "+ weather": CALENDAR + WEATHER + REALTIME,
                "Calendar + weather only (no real-time)": CALENDAR + WEATHER}
UPPER_Q = 0.9


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(p) - np.asarray(y))) / 60)


def summary(y, p):
    e = np.abs(np.asarray(p) - np.asarray(y)) / 60
    return {"MAE_min": float(e.mean()), "median_AE_min": float(np.median(e)),
            "pct_off_by_3min": float(100 * (e > 3).mean()), "bias_min": float(np.mean(np.asarray(p) - y) / 60)}


def hgb(**kw):
    return HistGradientBoostingRegressor(random_state=SEED, categorical_features=None, **kw)


def ridge(alpha=1.0):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=alpha))


GRID = {
    "Ridge regression": [("ridge", dict(alpha=a)) for a in (0.1, 10, 1000)],
    "Gradient boosting": [("hgb", dict(loss=l, learning_rate=lr, max_leaf_nodes=lv, max_iter=600,
                                        min_samples_leaf=100, l2_regularization=1.0))
                          for l in ("absolute_error", "squared_error") for lr in (0.05, 0.15) for lv in (31, 127)],
}
MAIN = "Gradient boosting"


def build(kind, params):
    return ridge(**params) if kind == "ridge" else hgb(**params)


def segments(df):
    seg = np.where(df.day_type > 0, "weekend / holiday",
                   np.where(df.minute >= 18 * 60, "weekday evening (18:00-00:30)", "weekday daytime"))
    return pd.Series(seg, index=df.index)


def main():
    d = pd.read_parquet(ROOT / "data" / "samples.parquet")
    tr, va = d[d.service_date <= TRAIN_END], d[(d.service_date > TRAIN_END) & (d.service_date <= VAL_END)]
    te = d[d.service_date > VAL_END]
    out = {"splits": {n: [str(x.service_date.min().date()), str(x.service_date.max().date()), int(x.service_date.nunique()), len(x)]
                      for n, x in dict(train=tr, validation=va, test=te).items()}}
    print(out["splits"])
    tr_s = tr.iloc[::2]  # every 2nd minute for the search (neighbouring minutes are near-duplicates)

    # ---- 1) model selection on validation
    search, best = {}, {}
    for name, grid in GRID.items():
        rows = []
        for kind, params in grid:
            t0 = time.time()
            m = build(kind, params).fit(tr_s[FEATURES], tr_s.truth)
            rows.append({"params": params, "val_MAE_min": mae(va.truth, m.predict(va[FEATURES])),
                         "fit_s": round(time.time() - t0, 1)})
            print(f"  {name} {params} -> val MAE {rows[-1]['val_MAE_min']:.3f} ({rows[-1]['fit_s']}s)")
        rows.sort(key=lambda r: r["val_MAE_min"])
        search[name], best[name] = rows, (grid[0][0], rows[0]["params"])
    # feature-set comparison for the main model, also on validation
    kind, params = best[MAIN]
    fs_rows = []
    for fs, cols in FEATURE_SETS.items():
        m = build(kind, params).fit(tr_s[cols], tr_s.truth)
        fs_rows.append({"feature_set": fs, "val_MAE_min": mae(va.truth, m.predict(va[cols]))})
    out["validation_search"], out["validation_feature_sets"] = search, fs_rows
    out["chosen"] = {n: b[1] for n, b in best.items()}
    out["baseline_validation"] = {r: mae(va.truth, va[r]) for r in ("rule_half_headway", "rule_countdown")}

    # ---- 2) upper bound (90%): quantile boosting + split-conformal on validation; rule + buffer baseline
    qparams = {k: v for k, v in params.items() if k != "loss"}
    q_tr = hgb(loss="quantile", quantile=UPPER_Q, **qparams).fit(tr_s[FEATURES], tr_s.truth)
    q_adj = float(np.quantile(va.truth - q_tr.predict(va[FEATURES]), UPPER_Q))  # shift so val coverage = 90%
    rule_buf = float(np.quantile(va.truth - va.rule_countdown, UPPER_Q))       # rule + fixed buffer
    out["upper_bound_calibration"] = {"model_shift_s": q_adj, "rule_buffer_s": rule_buf}

    # ---- 3) re-fit on train+validation, evaluate once on test
    trva = pd.concat([tr, va])
    trva_s = trva.iloc[::2]
    models = {n: build(*best[n]).fit(trva_s[FEATURES], trva_s.truth) for n in GRID}
    q_final = hgb(loss="quantile", quantile=UPPER_Q, **qparams).fit(trva_s[FEATURES], trva_s.truth)
    P = pd.DataFrame({"service_date": te.service_date.values, "minute": te.minute.values,
                      "truth": te.truth.values, "disruption": te.disruption.values,
                      "segment": segments(te).values,
                      "Half the scheduled headway": te.rule_half_headway.values,
                      "Countdown rule": te.rule_countdown.values})
    hist = tr.assign(seg=segments(tr), h=tr.minute // 60).groupby(["seg", "h"]).truth.median()
    P["Historical median"] = pd.MultiIndex.from_arrays([P.segment, P.minute // 60]).map(hist).to_numpy()
    for n, m in models.items():
        P[n] = m.predict(te[FEATURES])
    P["upper_model"] = q_final.predict(te[FEATURES]) + q_adj
    P["upper_rule"] = te.rule_countdown.values + rule_buf
    methods = ["Half the scheduled headway", "Historical median", "Countdown rule", "Ridge regression", MAIN]
    kinds = {m: ("ml" if m in GRID else "baseline") for m in methods}

    res = {}
    for m in methods:
        res[m] = {"kind": kinds[m], "all": summary(P.truth, P[m]),
                  "normal": summary(P.truth[P.disruption == 0], P[m][P.disruption == 0]),
                  "disruption": summary(P.truth[P.disruption == 1], P[m][P.disruption == 1]),
                  "your_use_case": summary(P.truth[P.segment != "weekday daytime"], P[m][P.segment != "weekday daytime"])}
        res[m]["by_segment"] = {s: summary(g.truth, g[m])["MAE_min"] for s, g in P.groupby("segment")}
        print(f"{m:28s} all {res[m]['all']['MAE_min']:.2f} | normal {res[m]['normal']['MAE_min']:.2f}"
              f" | disruption {res[m]['disruption']['MAE_min']:.2f} | evening+weekend {res[m]['your_use_case']['MAE_min']:.2f}")
    out["test"] = res

    def upper_stats(col):
        late = P.truth > P[col]
        g = {"late_pct": float(100 * late.mean()),
             "late_pct_your_use_case": float(100 * late[P.segment != "weekday daytime"].mean()),
             "late_pct_disruption": float(100 * late[P.disruption == 1].mean()),
             "mean_slack_min": float(((P[col] - P.truth)[~late]).mean() / 60),
             "mean_upper_min": float(P[col].mean() / 60)}
        return g
    out["upper_bound"] = {"Gradient boosting (90% quantile, calibrated)": upper_stats("upper_model"),
                          "Countdown rule + fixed buffer": upper_stats("upper_rule")}
    print(json.dumps(out["upper_bound"], indent=1))

    # disruption alert: rank minutes by predicted total; average precision + a 20-min threshold
    alert = {}
    for m in ["Countdown rule", MAIN]:
        flag = P[m] > 20 * 60
        tp = (flag & (P.disruption == 1)).sum()
        alert[m] = {"avg_precision": float(average_precision_score(P.disruption, P[m])),
                    "precision_at_20min": float(tp / max(flag.sum(), 1)),
                    "recall_at_20min": float(tp / max((P.disruption == 1).sum(), 1))}
    alert["base_rate"] = float(P.disruption.mean())
    out["disruption_alert"] = alert
    print(json.dumps(alert, indent=1))

    # ---- 4) explanations: permutation importance on a test subsample; ablation on test (val drove choice)
    sub = te.sample(40000, random_state=SEED)
    pi = permutation_importance(models[MAIN], sub[FEATURES], sub.truth, n_repeats=3, random_state=SEED,
                                scoring="neg_mean_absolute_error", n_jobs=-1)
    out["importance"] = sorted([{"feature": f, "mae_increase_min": float(v / 60)}
                                for f, v in zip(FEATURES, pi.importances_mean)], key=lambda r: -r["mae_increase_min"])
    abl = []
    for fs, cols in FEATURE_SETS.items():
        m = build(kind, params).fit(trva_s[cols], trva_s.truth)
        abl.append({"feature_set": fs, "val_MAE_min": next(r["val_MAE_min"] for r in fs_rows if r["feature_set"] == fs),
                    "test_MAE_min": mae(te.truth, m.predict(te[cols]))})
    out["ablation"] = abl

    # ---- chart data
    P["date"] = P.service_date.dt.strftime("%Y-%m-%d")
    # sample evening chosen by a fixed rule (not by looking at errors): last Saturday in the test set
    last_sat = P[P.service_date.dt.day_of_week == 5].date.max()
    out["sample_evening_date"] = last_sat
    ev = P[(P.date == last_sat) & (P.minute >= 17 * 60)]
    out["sample_evening"] = ev[["minute", "truth", "Countdown rule", MAIN, "upper_model"]].round(0).to_dict("records")
    worst = P.assign(err=(P[MAIN] - P.truth).abs()).groupby("date").agg(
        mae_ml=("err", "mean"), dis_min=("disruption", "sum")).sort_values("mae_ml", ascending=False).head(8)
    out["worst_days"] = worst.round(1).reset_index().to_dict("records")
    for c in ("mae_ml",):
        for r in out["worst_days"]:
            r[c] = round(r[c] / 60, 2)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "docs" / "data").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": models[MAIN], "upper": q_final, "upper_shift": q_adj, "features": FEATURES},
                ROOT / "models" / "gradient_boosting.joblib")
    P.drop(columns=["service_date"]).round(1).to_csv(ROOT / "results" / "test_predictions.csv.gz", index=False)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(
        {k: v for k, v in out.items() if k not in ("sample_evening",)}, indent=2, default=float))
    (ROOT / "docs" / "data" / "results.js").write_text("window.RESULTS = " + json.dumps(out, default=float) + ";\n")


if __name__ == "__main__":
    main()
