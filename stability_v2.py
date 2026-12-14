#!/usr/bin/env python3
"""
stability_v2.py -- Corrected shift-stability analysis (E4), replacing the stability part of
containment_eval.py.

Why a new analysis
  In containment_eval.py the operating point of every family was chosen as
  "max DeltaM subject to C <= c_target". With a strong detector this pushes the hard threshold
  down to the collateral cap (e.g. BERT: C = 0.030 instead of 0.0004 at tau = 0.5, for +0.0006
  DeltaM). The threshold then sits inside the mass of legitimate scores, which inflates its
  sensitivity to score shift. Comparing means of the ratio max|dC|/W1 across cells is also
  dominated by a few cells with tiny W1.

What this script does
  For every configuration (network, T_det, K, policy) and every detector/seed:
    selection "canonical": hard threshold tau_d = 0.5 vs soft rule (gamma=1, k, tau=0.5) -- no tuning
    selection "J(lam)":    operating point maximising J = DeltaM - lam * C, separately for the hard
                           family (101 score-quantile thresholds) and for each soft steepness k
                           (gamma in {.25,.5,.75,1} x tau in {.1..9}), lam in --lams
  Each operating point is fixed at delta = 0 and evaluated under s' = sigmoid(logit(s) + delta).
  Reported per cell: DeltaM(0), C(0), max|dC|, max|dM| over delta != 0, and max|dC|/W1.
  Summaries use medians and inter-quartile ranges per detector (heavy-tailed ratios).

Hard-threshold outcomes use the closed form of Proposition 1 (DeltaM = TPR r_max, C = FPR r_max);
soft outcomes integrate the mean response curve (Eq. decomposition).

USAGE
  python stability_v2.py --resp results/response_curves.csv \
      --scores results/detection/scores_calibrated.csv --out results/stability_v2/ \
      [--networks Facebook PagePage] [--lams 1 5] [--workers 4]
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

SHIFTS = [-2, -1.5, -1, -0.5, -0.25, 0.25, 0.5, 1, 1.5, 2]
KS = [1, 2, 5, 10, 20, 50]
GAMMAS = [0.25, 0.5, 0.75, 1.0]
TAUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def shift(s, d):
    p = np.clip(s, 1e-6, 1 - 1e-6)
    return sigmoid(np.log(p / (1 - p)) + d)


def soft_out(s, y, ag, phi, g, k, t):
    a = 1 - g * sigmoid(k * (s - t))
    reach = np.interp(a, ag, phi)
    return 1 - reach[y == 1].mean() / phi[-1], 1 - reach[y == 0].mean() / phi[-1]


def hard_out(s, y, rmax, td):
    return rmax * np.mean(s[y == 1] >= td), rmax * np.mean(s[y == 0] >= td)


_W = {}


def _init(curves, groups, lams):
    _W.update(curves=curves, groups=groups, lams=lams)


def run_config(key):
    ag, phi = _W["curves"][key]
    rmax = 1 - phi[0] / phi[-1]
    rows = []
    for (model, seed), s, y in _W["groups"]:
        shifted = {d: shift(s, d) for d in SHIFTS}
        w1 = {d: (wasserstein_distance(s[y == 0], shifted[d][y == 0]),
                  wasserstein_distance(s[y == 1], shifted[d][y == 1])) for d in SHIFTS}
        taus_h = np.unique(np.quantile(s, np.linspace(0, 1, 101)))
        hard_pts = [(td, *hard_out(s, y, rmax, td)) for td in taus_h]
        soft_pts = {k: [((g, k, t), *soft_out(s, y, ag, phi, g, k, t)) for g, t in itertools.product(GAMMAS, TAUS)]
                    for k in KS}
        ops = [("canonical", "hard", np.inf, (0.5,))] + [("canonical", "soft", k, (1.0, k, 0.5)) for k in KS]
        for lam in _W["lams"]:
            best = max(hard_pts, key=lambda p: p[1] - lam * p[2])
            ops.append((f"J{lam:g}", "hard", np.inf, (best[0],)))
            for k in KS:
                b = max(soft_pts[k], key=lambda p: p[1] - lam * p[2])
                ops.append((f"J{lam:g}", "soft", k, b[0]))
        for sel, fam, k, par in ops:
            f = (lambda ss: hard_out(ss, y, rmax, par[0])) if fam == "hard" else \
                (lambda ss: soft_out(ss, y, ag, phi, *par))
            dM0, C0 = f(s)
            dC = np.array([f(shifted[d])[1] - C0 for d in SHIFTS])
            dMs = np.array([f(shifted[d])[0] - dM0 for d in SHIFTS])
            W1r = np.array([w1[d][0] for d in SHIFTS])
            rows.append(dict(network=key[0], T_det=key[1], K=key[2], policy=key[3], model=model, seed=seed,
                             selection=sel, family=fam, k=k, params=str(par), r_max=rmax,
                             dM_at_0=dM0, C_at_0=C0, max_abs_dC=np.abs(dC).max(), max_abs_dM=np.abs(dMs).max(),
                             max_dC_per_W1=np.max(np.abs(dC) / W1r),
                             dC_at_plus1=dC[SHIFTS.index(1)], dC_at_minus1=dC[SHIFTS.index(-1)]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resp", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--networks", nargs="+", default=None)
    ap.add_argument("--lams", type=float, nargs="+", default=[1.0, 5.0])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = pd.read_csv(a.resp)
    if a.networks:
        R = R[R.network.isin(a.networks)]
    curves = {}
    for key, g in R.groupby(["network", "T_det", "K", "policy"]):
        m = g.groupby("a").support_final.mean()
        curves[key] = (m.index.to_numpy(float), m.to_numpy(float))
    S = pd.read_csv(a.scores)
    groups = [((m, sd), g.s.to_numpy(float), g.y.to_numpy(int)) for (m, sd), g in S.groupby(["model", "seed"])]
    t0 = time.time()
    rows = []
    with Pool(a.workers, initializer=_init, initargs=(curves, groups, a.lams)) as pool:
        for i, r in enumerate(pool.imap_unordered(run_config, list(curves)), 1):
            rows += r
            if i % 10 == 0:
                print(f"{i}/{len(curves)} configs, {(time.time()-t0)/60:.1f} min", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(a.out, "stability_cells.csv"), index=False)
    q = lambda x: x.quantile(0.25)
    Q = lambda x: x.quantile(0.75)
    summ = (D.groupby(["selection", "model", "family", "k"])
            .agg(dM_at_0=("dM_at_0", "median"), C_at_0=("C_at_0", "median"),
                 max_abs_dC_med=("max_abs_dC", "median"), max_abs_dC_q1=("max_abs_dC", q),
                 max_abs_dC_q3=("max_abs_dC", Q), per_W1_med=("max_dC_per_W1", "median"))
            .reset_index())
    summ.to_csv(os.path.join(a.out, "stability_summary.csv"), index=False)
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
