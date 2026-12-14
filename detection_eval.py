#!/usr/bin/env python3
"""
detection_eval.py -- Detection metrics, calibration and score export (Sections 4.1 and 5.1).

INPUT  predictions.csv  (one row per model x seed x item, val AND test splits)
         model, seed, item_id, split, y, p_fake [, logit]
       y = 1 means misinformation. p_fake = the model's raw probability of the fake class.
       If 'logit' is present (neural models), temperature scaling is fitted on it.

STEPS
  1. Integrity: every (model, seed) must be evaluated on the identical test item set;
     the script stops otherwise (the issue found in Table 1 of the original manuscript).
  2. Calibration fitted on the validation split only:
        temperature scaling (if logits available), else Platt scaling, or isotonic (--calib).
  3. Test metrics, positive class = fake: Acc, Precision, Recall, F1, macro-F1, ROC-AUC, PR-AUC,
     Brier, ECE (15 equal-width bins), before and after calibration; confusion matrices.
  4. Mean +/- SD over seeds and 95% t-intervals.

OUTPUT detection_metrics.csv, detection_summary.csv, confusion_matrices.csv,
       scores_calibrated.csv (model, seed, item_id, y, s, s_raw)  -> input of containment_eval.py

USAGE
  python detection_eval.py --pred results/predictions.csv --out results/detection/ [--calib auto]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import t as tdist
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

EPS = 1e-7


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def ece(y, s, bins=15):
    """Expected calibration error of P(fake) (positive-class reliability), equal-width bins."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - s[m].mean())
    return e


def fit_calibrator(kind, z_val, y_val, p_val):
    if kind == "temperature":
        nll = lambda T: -np.mean(y_val * np.log(sigmoid(z_val / T) + EPS)
                                 + (1 - y_val) * np.log(1 - sigmoid(z_val / T) + EPS))
        T = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
        return lambda z, p: sigmoid(z / T), {"T": T}
    if kind == "platt":
        lr = LogisticRegression(C=1e6).fit(logit(p_val).reshape(-1, 1), y_val)
        return lambda z, p: lr.predict_proba(logit(p).reshape(-1, 1))[:, 1], {
            "a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
    if kind == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_val, y_val)
        return lambda z, p: iso.predict(p), {}
    return lambda z, p: p, {}


def metrics(y, s, thr=0.5):
    yhat = (s >= thr).astype(int)
    return dict(acc=accuracy_score(y, yhat), prec=precision_score(y, yhat, zero_division=0),
                rec=recall_score(y, yhat), f1=f1_score(y, yhat),
                macro_f1=f1_score(y, yhat, average="macro"),
                roc_auc=roc_auc_score(y, s), pr_auc=average_precision_score(y, s),
                brier=brier_score_loss(y, s), ece=ece(y, s), pos_share=y.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib", default="auto", choices=["auto", "temperature", "platt", "isotonic", "none"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    P = pd.read_csv(args.pred)
    has_logit = "logit" in P.columns

    # 1. identical test sets
    for seed, g in P[P.split == "test"].groupby("seed"):
        sets = {m: frozenset(h.item_id) for m, h in g.groupby("model")}
        ref = next(iter(sets.values()))
        bad = [m for m, s in sets.items() if s != ref]
        if bad:
            raise SystemExit(f"seed {seed}: models {bad} use a different test set -- fix before reporting")

    rows, cms, scores = [], [], []
    for (model, seed), g in P.groupby(["model", "seed"]):
        val, te = g[g.split == "val"], g[g.split == "test"]
        z_val = val["logit"].to_numpy() if has_logit and val["logit"].notna().all() else logit(val.p_fake.to_numpy())
        z_te = te["logit"].to_numpy() if has_logit and te["logit"].notna().all() else logit(te.p_fake.to_numpy())
        kind = args.calib
        if kind == "auto":
            kind = "temperature" if (has_logit and val["logit"].notna().all()) else "platt"
        cal, params = fit_calibrator(kind, z_val, val.y.to_numpy(), val.p_fake.to_numpy())
        y = te.y.to_numpy()
        s_raw = te.p_fake.to_numpy()
        s_cal = np.clip(cal(z_te, s_raw), 0, 1)
        for tag, s in (("raw", s_raw), ("calibrated", s_cal)):
            rows.append(dict(model=model, seed=seed, scores=tag, calibrator=kind if tag != "raw" else "-",
                             **metrics(y, s)))
        tn, fp, fn, tp = confusion_matrix(y, (s_cal >= 0.5).astype(int), labels=[0, 1]).ravel()
        cms.append(dict(model=model, seed=seed, tn=tn, fp=fp, fn=fn, tp=tp, **params))
        scores.append(pd.DataFrame(dict(model=model, seed=seed, item_id=te.item_id.to_numpy(),
                                        y=y, s=s_cal, s_raw=s_raw)))

    M = pd.DataFrame(rows)
    M.to_csv(os.path.join(args.out, "detection_metrics.csv"), index=False)
    pd.DataFrame(cms).to_csv(os.path.join(args.out, "confusion_matrices.csv"), index=False)
    pd.concat(scores).to_csv(os.path.join(args.out, "scores_calibrated.csv"), index=False)

    num = [c for c in M.columns if c not in ("model", "seed", "scores", "calibrator")]
    agg = []
    for (model, tag), g in M.groupby(["model", "scores"]):
        n = len(g)
        r = dict(model=model, scores=tag, n_seeds=n)
        for c in num:
            m, sd = g[c].mean(), g[c].std(ddof=1) if n > 1 else np.nan
            hw = tdist.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
            r[c + "_mean"], r[c + "_sd"], r[c + "_ci95"] = m, sd, hw
        agg.append(r)
    pd.DataFrame(agg).to_csv(os.path.join(args.out, "detection_summary.csv"), index=False)
    print(pd.DataFrame(agg)[["model", "scores", "f1_mean", "f1_sd", "roc_auc_mean", "ece_mean"]])


if __name__ == "__main__":
    main()
