"""One pre-registered attempt at a disruption warning ("don't go wait at DTX right now").

Decided BEFORE running (2026-12-10, with the project owner):
  * one method only: a gradient-boosting classifier for P(disruption), same features as the
    main model; the regression model is left unchanged
  * the threshold and the go/no-go decision use the VALIDATION set only
  * success = on validation, recall >= 25% while precision >= 50%
    (reference: the regression model's "predicted total > 20 min" alert)
  * the test set is scored once, with the classifier trained on the training period only
    (re-fitting would shift the probabilities the validation threshold was set on)
Disruption (label) = actual wait > max(2 x scheduled headway, 15 min).
Usage:  python -m src.alert  ->  results/alert.json, docs/data/alert.js
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, precision_recall_curve

from .train_eval import FEATURES, SEED, TRAIN_END, VAL_END

ROOT = Path(__file__).resolve().parents[1]
MIN_PRECISION, TARGET_RECALL = 0.50, 0.25


def pr_at(y, flag):
    tp = int((flag & (y == 1)).sum())
    return {"precision": tp / max(int(flag.sum()), 1), "recall": tp / max(int((y == 1).sum()), 1),
            "alerts_pct_of_minutes": float(100 * flag.mean())}


def main():
    d = pd.read_parquet(ROOT / "data" / "samples.parquet")
    tr = d[d.service_date <= TRAIN_END].iloc[::2]
    va = d[(d.service_date > TRAIN_END) & (d.service_date <= VAL_END)]
    te = d[d.service_date > VAL_END]
    print(f"disruption rate: train {tr.disruption.mean():.3%}, val {va.disruption.mean():.3%}, test {te.disruption.mean():.3%}")

    clf = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, max_iter=400,
                                         min_samples_leaf=100, l2_regularization=1.0, random_state=SEED)
    clf.fit(tr[FEATURES], tr.disruption)
    p_va = clf.predict_proba(va[FEATURES])[:, 1]

    # reference on validation: regression model (trained on train only) alerting at > 20 min
    chosen = json.loads((ROOT / "results" / "metrics.json").read_text())["chosen"]["Gradient boosting"]
    reg = HistGradientBoostingRegressor(random_state=SEED, **chosen).fit(tr[FEATURES], tr.truth)
    ref_va = pr_at(va.disruption.values, reg.predict(va[FEATURES]) > 20 * 60)

    # threshold: highest recall with precision >= MIN_PRECISION (validation)
    prec, rec, thr = precision_recall_curve(va.disruption, p_va)
    ok = np.where(prec[:-1] >= MIN_PRECISION)[0]
    if len(ok):
        k = ok[np.argmax(rec[:-1][ok])]
        threshold = float(thr[k])
    else:
        threshold = float("nan")
    val_at = pr_at(va.disruption.values, p_va >= threshold) if len(ok) else {"precision": 0, "recall": 0}
    success = bool(len(ok) and val_at["recall"] >= TARGET_RECALL and val_at["precision"] >= MIN_PRECISION)
    out = {"criterion": {"min_precision": MIN_PRECISION, "target_recall": TARGET_RECALL},
           "validation": {"classifier_avg_precision": float(average_precision_score(va.disruption, p_va)),
                          "classifier_at_threshold": val_at, "threshold": threshold,
                          "regression_alert_20min": ref_va},
           "success_on_validation": success}
    print(json.dumps(out, indent=1))

    # test: scored once, either way (reported honestly)
    p_te = clf.predict_proba(te[FEATURES])[:, 1]
    ref_te = pr_at(te.disruption.values, reg.predict(te[FEATURES]) > 20 * 60)
    out["test"] = {"classifier_avg_precision": float(average_precision_score(te.disruption, p_te)),
                   "classifier_at_threshold": pr_at(te.disruption.values, p_te >= threshold) if success else None,
                   "regression_alert_20min": ref_te, "base_rate": float(te.disruption.mean())}
    # how early does it warn? for each disruption episode in test, minutes from start to first alert
    if success:
        e = te.assign(alert=p_te >= threshold).sort_values(["service_date", "minute"])
        e["new_ep"] = (e.disruption.diff() == 1) | (e.minute.diff() != 1)
        e["ep"] = (e.new_ep & (e.disruption == 1)).cumsum()
        eps = e[e.disruption == 1].groupby("ep")
        caught = eps.alert.any()
        out["test"]["episodes"] = {"n": int(len(caught)), "caught_pct": float(100 * caught.mean()),
                                   "long_episodes_caught_pct": float(100 * caught[eps.size() >= 10].mean())}
        joblib.dump({"model": clf, "threshold": threshold, "features": FEATURES}, ROOT / "models" / "disruption_alert.joblib")
    print(json.dumps(out["test"], indent=1))
    (ROOT / "results" / "alert.json").write_text(json.dumps(out, indent=2))
    (ROOT / "docs" / "data" / "alert.js").write_text("window.ALERT = " + json.dumps(out) + ";\n")


if __name__ == "__main__":
    main()
