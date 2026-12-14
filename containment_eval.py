#!/usr/bin/env python3
"""
containment_eval.py -- Couples detector scores with HISB intervention response curves.

Implements Section 4.3-4.5 and the evaluation protocol of the revised manuscript.

For every configuration c = (network, T_det, K, policy) the simulator provides, for each run r,
the response curve Phi_r(a) = final Support share when the target set's supportive
transmissions are multiplied by a.  For a score-to-intervention rule a(s) and a detector with
test-set scores {s_x, y_x}:

    MR_r = mean_{x: y_x=1} Phi_r(a(s_x))      (misinformation reach)
    LR_r = mean_{x: y_x=0} Phi_r(a(s_x))      (legitimate-content reach)
    DeltaM_r = 1 - MR_r / Phi_r(1)            (relative misinformation reduction)
    C_r      = 1 - LR_r / Phi_r(1)            (collateral suppression of legitimate content)

Rules implemented
    hard(tau_d)        a = 0 if s >= tau_d else 1                      (detector-triggered blocking)
    oracle             a = 0 if y = 1 else 1                           (perfect detector)
    dim(gamma,k,tau)   a = 1 - gamma * sigmoid(k (s - tau))            (Eq. 8 of the revision)
    const(c)           a = c for every item                            (no NLP, matched intensity)
    shuffled-dim       dim applied to scores permuted across items     (destroys the s-y link)

Outputs (CSV): metrics per (config, detector, seed, rule), frontier points, efficiency gaps at
matched collateral, shift-robustness curves, and paired statistical tests (Holm-corrected).

USAGE
  python containment_eval.py --resp results/response_curves.csv \
        --scores results/scores_calibrated.csv --out results/containment/ [--boot 1000] [--workers 11]
"""
from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, wilcoxon

# --------------------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------------------


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def a_hard(s, tau_d):
    return np.where(s >= tau_d, 0.0, 1.0)


def a_dim(s, gamma, k, tau):
    return 1.0 - gamma * sigmoid(k * (s - tau))


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def shift_scores(s, delta):
    """Monotone calibration shift s' = sigmoid(logit(s) + delta)."""
    return sigmoid(logit(s) + delta)


# --------------------------------------------------------------------------------------
# Response curves
# --------------------------------------------------------------------------------------


def load_response(path):
    df = pd.read_csv(path)
    curves = {}
    for key, g in df.groupby(["network", "T_det", "K", "policy"]):
        piv = g.pivot_table(index="run", columns="a", values="support_final")
        a_grid = piv.columns.to_numpy(dtype=float)
        if not np.isclose(a_grid.max(), 1.0) or not np.isclose(a_grid.min(), 0.0):
            raise ValueError("a_grid must contain 0 and 1")
        curves[key] = (a_grid, piv.to_numpy(dtype=float))  # (R x J)
    return curves


def evaluate(a_grid, Phi, a_vals, y):
    """Reach of every item in every run for intervention levels a_vals (one per item).

    Returns per-run misinformation reach MR_r, legitimate reach LR_r, NP reach, and the
    ratio-of-expectations estimates DeltaM = 1 - E[MR]/E[Phi(1)], C = 1 - E[LR]/E[Phi(1)]
    (per-run ratios are undefined when a cascade dies out, Phi_r(1) = 0).
    """
    R = Phi.shape[0]
    reach = np.empty((R, len(a_vals)))
    for r in range(R):
        reach[r] = np.interp(a_vals, a_grid, Phi[r])
    np_reach = Phi[:, -1]
    fake, real = y == 1, y == 0
    MR = reach[:, fake].mean(1)
    LR = reach[:, real].mean(1) if real.any() else np.full(R, np.nan)
    dM = 1 - MR.mean() / np_reach.mean()
    C = 1 - LR.mean() / np_reach.mean() if real.any() else np.nan
    return dict(MR=MR, LR=LR, NP=np_reach, dM=dM, C=C, reach=reach)


def boot_ci(reach, y, np_reach, B=1000, rng=None, alpha=0.05, chunk=200):
    """Two-level percentile bootstrap (runs and items) for DeltaM and C."""
    # Vectorised but statistically identical to drawing run indices rr and item indices f with
    # replacement and averaging reach[rr][:, f]: a resample is represented by its draw counts
    # (W_run, W_item), and mean(reach[ix_(rr, f)]) = W_run @ reach_f @ W_item / (R * n_f).
    rng = rng or np.random.default_rng(0)
    R, n = reach.shape
    fi, ri = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    reach_f = reach[:, fi]
    reach_r = reach[:, ri] if len(ri) else None
    dM_b, C_b = np.empty(B), np.full(B, np.nan)

    def counts(n_cat, bc):
        idx = rng.integers(0, n_cat, (bc, n_cat)) + (np.arange(bc) * n_cat)[:, None]
        return np.bincount(idx.ravel(), minlength=bc * n_cat).reshape(bc, n_cat).astype(float)

    for b0 in range(0, B, chunk):
        bc = min(chunk, B - b0)
        Wr = counts(R, bc)                                   # (bc x R) run-draw counts
        den = Wr @ np_reach / R                              # mean NP reach of the resampled runs
        Wf = counts(len(fi), bc)                             # (bc x n_f) item-draw counts
        num = np.einsum("br,rb->b", Wr, reach_f @ Wf.T) / (R * len(fi))
        dM_b[b0:b0 + bc] = 1 - num / den
        if reach_r is not None:
            Wq = counts(len(ri), bc)
            num = np.einsum("br,rb->b", Wr, reach_r @ Wq.T) / (R * len(ri))
            C_b[b0:b0 + bc] = 1 - num / den
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return (np.percentile(dM_b, [lo, hi]), np.nanpercentile(C_b, [lo, hi]) if len(ri) else (np.nan, np.nan))


# --------------------------------------------------------------------------------------
# Analytical results (Propositions 1-3 of the revision)
# --------------------------------------------------------------------------------------


def hard_closed_form(s, y, tau_d, a_grid, Phi):
    """Proposition 2: DeltaM = TPR * r_max and C = FPR * r_max, r_max = 1 - E[Phi(0)]/E[Phi(1)]."""
    tpr = np.mean(s[y == 1] >= tau_d)
    fpr = np.mean(s[y == 0] >= tau_d) if (y == 0).any() else np.nan
    r_max = 1 - Phi[:, 0].mean() / Phi[:, -1].mean()
    return tpr * r_max, fpr * r_max


def upper_concave_envelope(C, dM):
    """Upper concave hull of points (C, dM) including (0,0); randomised mixing of thresholds."""
    pts = sorted(set(zip(np.round(C, 12), np.round(dM, 12))) | {(0.0, 0.0)})
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    hx, hy = np.array([h[0] for h in hull]), np.array([h[1] for h in hull])
    # keep the non-decreasing part (upper-left frontier)
    keep = np.maximum.accumulate(hy) == hy
    return hx[keep], hy[keep]


def response_lipschitz(a_grid, Phi):
    """Empirical Lipschitz constant of r(a) = 1 - Phi(a)/Phi(1) (mean curve)."""
    r = 1 - Phi.mean(0) / Phi.mean(0)[-1]
    return np.max(np.abs(np.diff(r) / np.diff(a_grid)))


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (m - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def paired_test(x, y):
    """Wilcoxon signed-rank on paired per-run values (CRN) + matched-pairs rank-biserial r."""
    d = np.asarray(x) - np.asarray(y)
    d = d[~np.isnan(d)]
    d = d[d != 0]
    if len(d) < 6:
        return np.nan, np.nan, np.mean(x) - np.mean(y)
    stat, p = wilcoxon(d)
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    rb = (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()
    return p, rb, np.mean(x) - np.mean(y)


# --------------------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------------------

DIM_GRID = dict(gamma=[0.25, 0.5, 0.75, 1.0], k=[1, 2, 5, 10, 20, 50],
                tau=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])


# Worker state (set once per process by _init_worker; Windows uses spawn, so pass via initargs)
_W = {}


def _init_worker(curves, score_groups, opts):
    _W.update(curves=curves, groups=score_groups, opts=opts)


def process_config(task):
    """All detector/seed/rule computations for one configuration (network, T_det, K, policy)."""
    idx, key = task
    net, Tdet, K, pol = key
    a_grid, Phi = _W["curves"][key]
    opts = _W["opts"]
    # independent, reproducible random stream per configuration
    rng = np.random.default_rng([12345, idx])
    metric_rows, frontier_rows, gap_rows, shift_rows, test_rows = [], [], [], [], []
    L_r = response_lipschitz(a_grid, Phi)
    shifts = opts["shifts"]
    for (model, seed), s, y in _W["groups"]:
        rules = {"oracle": np.where(y == 1, 0.0, 1.0), "hard@0.5": a_hard(s, 0.5)}
        rules["dim(1,10,0.5)"] = a_dim(s, 1.0, 10, 0.5)
        if opts["k_paper"] is not None:
            rules[f"DIM-orig(k={opts['k_paper']:g})"] = a_dim(s, 1.0, opts["k_paper"], 0.5)
        mean_dim = rules["dim(1,10,0.5)"].mean()
        rules[f"const({mean_dim:.3f})"] = np.full_like(s, mean_dim)
        rules["shuffled-dim(1,10,0.5)"] = a_dim(rng.permutation(s), 1.0, 10, 0.5)
        per_run = {}
        for name, a_vals in rules.items():
            ev = evaluate(a_grid, Phi, a_vals, y)
            (dlo, dhi), (clo, chi) = boot_ci(ev["reach"], y, ev["NP"], B=opts["boot"], rng=rng)
            del ev["reach"]  # large; not needed after the bootstrap
            per_run[name] = ev
            metric_rows.append(dict(network=net, T_det=Tdet, K=K, policy=pol, model=model,
                                    seed=seed, rule=name, dM=ev["dM"], dM_lo=dlo, dM_hi=dhi,
                                    C=ev["C"], C_lo=clo, C_hi=chi,
                                    MR_mean=ev["MR"].mean(), MR_sd=ev["MR"].std(ddof=1),
                                    LR_mean=np.nanmean(ev["LR"]), NP_mean=ev["NP"].mean(),
                                    NP_sd=ev["NP"].std(ddof=1), n_runs=len(ev["MR"]),
                                    mean_a_fake=a_vals[y == 1].mean(),
                                    mean_a_real=a_vals[y == 0].mean() if (y == 0).any() else np.nan))
        # closed-form check for hard blocking (Proposition 2)
        cf_dM, cf_C = hard_closed_form(s, y, 0.5, a_grid, Phi)
        assert np.isclose(cf_dM, per_run["hard@0.5"]["dM"], atol=1e-9), "Prop. 2 check failed"

        # paired tests (CRN, per run) on absolute reach, reference = dim(1,10,0.5)
        ref = per_run["dim(1,10,0.5)"]
        for name, ev in per_run.items():
            if name == "dim(1,10,0.5)":
                continue
            p_d, rb_d, diff_d = paired_test(ref["MR"], ev["MR"])
            p_c, rb_c, diff_c = paired_test(ref["LR"], ev["LR"])
            test_rows.append(dict(network=net, T_det=Tdet, K=K, policy=pol, model=model,
                                  seed=seed, comparison=f"dim(1,10,0.5) vs {name}",
                                  MR_diff=diff_d, MR_p=p_d, MR_rb=rb_d,
                                  LR_diff=diff_c, LR_p=p_c, LR_rb=rb_c))

        # frontiers (mean over runs)
        Phi_bar = Phi.mean(0, keepdims=True)
        taus = np.unique(np.quantile(s, np.linspace(0, 1, 101)))
        hard_pts = []
        for td in taus:
            ev = evaluate(a_grid, Phi_bar, a_hard(s, td), y)
            dM, C = ev["dM"], ev["C"]
            hard_pts.append((C, dM))
            frontier_rows.append(dict(network=net, T_det=Tdet, K=K, policy=pol, model=model,
                                      seed=seed, family="hard", gamma=1, k=np.inf, tau=td,
                                      C=C, dM=dM))
        hx, hy = upper_concave_envelope(*map(np.array, zip(*hard_pts)))
        for gm, kk, tt in itertools.product(*DIM_GRID.values()):
            ev = evaluate(a_grid, Phi_bar, a_dim(s, gm, kk, tt), y)
            dM, C = ev["dM"], ev["C"]
            frontier_rows.append(dict(network=net, T_det=Tdet, K=K, policy=pol, model=model,
                                      seed=seed, family="dim", gamma=gm, k=kk, tau=tt,
                                      C=C, dM=dM))
            gap_rows.append(dict(network=net, T_det=Tdet, K=K, policy=pol, model=model, seed=seed,
                                 gamma=gm, k=kk, tau=tt, C=C, dM_dim=dM,
                                 dM_hard_env=np.interp(C, hx, hy),
                                 gap=np.interp(C, hx, hy) - dM))

        # shift robustness at a fixed collateral budget (operating points fixed at delta=0)
        hard_ok = [(c, d, td) for (c, d), td in zip(hard_pts, taus) if c <= opts["c_target"]]
        td_star = max(hard_ok, key=lambda z: z[1])[2] if hard_ok else 1.0
        # efficiency-stability trade-off: for each steepness k, the most efficient (gamma, tau)
        # within the collateral budget is fixed at delta = 0 and then exposed to score shifts.
        fams = [("hard", np.inf, 1.0, td_star)]
        for kk in DIM_GRID["k"]:
            best = None
            for gm, tt in itertools.product(DIM_GRID["gamma"], DIM_GRID["tau"]):
                ev = evaluate(a_grid, Phi_bar, a_dim(s, gm, kk, tt), y)
                if ev["C"] <= opts["c_target"] and (best is None or ev["dM"] > best[0]):
                    best = (ev["dM"], gm, tt)
            if best is not None:
                fams.append(("dim", kk, best[1], best[2]))
        for fam, kk, gm, tt in fams:
            for dlt in shifts:
                s2 = shift_scores(s, dlt)
                a_vals = a_hard(s2, tt) if fam == "hard" else a_dim(s2, gm, kk, tt)
                ev = evaluate(a_grid, Phi_bar, a_vals, y)
                shift_rows.append(dict(
                    network=net, T_det=Tdet, K=K, policy=pol, model=model, seed=seed,
                    family=fam, k=kk, gamma=gm, tau=tt, shift=dlt,
                    W1_real=wasserstein_distance(s[y == 0], s2[y == 0]) if (y == 0).any() else np.nan,
                    W1_fake=wasserstein_distance(s[y == 1], s2[y == 1]),
                    dM=ev["dM"], C=ev["C"],
                    lipschitz_bound=(L_r * gm * kk / 4) if fam == "dim" else np.inf))
    parts = dict(metrics=pd.DataFrame(metric_rows), frontier=pd.DataFrame(frontier_rows),
                 efficiency_gap=pd.DataFrame(gap_rows), shift_robustness=pd.DataFrame(shift_rows),
                 stability_tradeoff=stability_summary(pd.DataFrame(shift_rows)),
                 paired_tests=pd.DataFrame(test_rows))
    path = part_path(opts["parts_dir"], idx)
    pd.to_pickle(parts, path + ".tmp")
    os.replace(path + ".tmp", path)  # atomic: a part file is either complete or absent
    return idx


TABLES = ["metrics", "frontier", "efficiency_gap", "shift_robustness", "stability_tradeoff",
          "paired_tests"]


def part_path(parts_dir, idx):
    return os.path.join(parts_dir, f"cfg{idx:03d}.pkl")


def stability_summary(sh):
    if not len(sh):
        return pd.DataFrame()
    keys = ["network", "T_det", "K", "policy", "model", "seed", "family", "k"]
    summ = []
    for key, g in sh.groupby(keys):
        g0 = g[g["shift"] == 0.0].iloc[0]
        nz = g[g["shift"] != 0.0]
        summ.append(dict(zip(keys, key), dM_at_0=g0.dM, C_at_0=g0.C,
                         max_abs_dC=np.max(np.abs(nz.C - g0.C)),
                         max_abs_dM=np.max(np.abs(nz.dM - g0.dM)),
                         max_dC_per_W1=np.max(np.abs(nz.C - g0.C) / nz.W1_real)))
    return pd.DataFrame(summ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resp", required=True)
    ap.add_argument("--scores", required=True,
                    help="CSV: model,seed,item_id,y,s  (s = calibrated P(fake), test split only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--k_paper", type=float, default=None,
                    help="k used in the original manuscript (reported as the 'DIM-orig' rule)")
    ap.add_argument("--c_target", type=float, default=0.05,
                    help="collateral budget used to fix operating points for the shift study")
    ap.add_argument("--shifts", default="-2,-1.5,-1,-0.5,-0.25,0,0.25,0.5,1,1.5,2")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="parallel processes (default: number of CPUs - 1)")
    ap.add_argument("--only", type=int, default=None,
                    help="process only the first N configurations (for testing)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    curves = load_response(args.resp)
    S = pd.read_csv(args.scores)
    groups = [((m, sd), g["s"].to_numpy(float), g["y"].to_numpy(int))
              for (m, sd), g in S.groupby(["model", "seed"])]
    parts_dir = os.path.join(args.out, "_parts")
    os.makedirs(parts_dir, exist_ok=True)
    opts = dict(boot=args.boot, k_paper=args.k_paper, c_target=args.c_target,
                shifts=list(map(float, args.shifts.split(","))), parts_dir=parts_dir)
    tasks = list(enumerate(curves.keys()))
    if args.only is not None:
        tasks = tasks[:args.only]
    # resume: configurations whose part file already exists are skipped
    todo = [t for t in tasks if not os.path.exists(part_path(parts_dir, t[0]))]

    # one BLAS thread per worker process (avoid oversubscription); inherited by spawned workers
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")

    t0 = time.time()
    print(f"{len(tasks)} configurations x {len(groups)} detector/seed pairs, "
          f"{len(tasks) - len(todo)} already done, {args.workers} workers", flush=True)
    done = 0
    if todo and args.workers > 1:
        with mp.Pool(args.workers, initializer=_init_worker, initargs=(curves, groups, opts)) as pool:
            for _ in pool.imap_unordered(process_config, todo):
                done += 1
                _progress(done, len(todo), t0)
    elif todo:
        _init_worker(curves, groups, opts)
        for task in todo:
            process_config(task)
            done += 1
            _progress(done, len(todo), t0)

    # assemble: stream every table to CSV part by part (low memory)
    print("assembling output tables ...", flush=True)
    for name in TABLES:
        if name == "paired_tests":
            continue
        out = os.path.join(args.out, f"{name}.csv")
        header = True
        with open(out, "w", newline="", encoding="utf-8") as fh:
            for idx, _ in tasks:
                df = pd.read_pickle(part_path(parts_dir, idx))[name]
                if len(df):
                    df.to_csv(fh, index=False, header=header)
                    header = False
    # paired tests need all p-values together for the Holm correction (small table)
    T = pd.concat([pd.read_pickle(part_path(parts_dir, idx))["paired_tests"] for idx, _ in tasks],
                  ignore_index=True)
    if len(T):
        for col in ("MR_p", "LR_p"):
            ok = T[col].notna()
            T.loc[ok, col + "_holm"] = holm(T.loc[ok, col].to_numpy())
    T.to_csv(os.path.join(args.out, "paired_tests.csv"), index=False)
    print(f"done in {(time.time() - t0) / 60:.1f} min; written:", sorted(os.listdir(args.out)),
          f"(per-configuration parts kept in {parts_dir}; delete them once you are satisfied)",
          flush=True)


def _progress(done, total, t0):
    el = time.time() - t0
    eta = el / done * (total - done)
    print(f"[{done}/{total}] elapsed {el / 60:.1f} min, ETA {eta / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
