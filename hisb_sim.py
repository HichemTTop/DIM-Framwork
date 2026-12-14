#!/usr/bin/env python3
"""
hisb_sim.py -- Revised HISB diffusion with budgeted, detector-informed interventions.

Implements the model of Sections 3-4 of the revised manuscript:
  * node states: 0 = Unaware, 1 = Support, 2 = Questioning, 3 = Denial, 4 = Neutral
  * attraction   A_u(t) = A_int * exp(-beta_u tau_u) * |sin(omega_u tau_u + delta_u)|
  * supportive messages are emitted by Support nodes, refuting messages by
    Questioning/Denial nodes (Eq. 4 and Eq. 4b of the revision)
  * acceptance   p^acc_{u,v} = d_u / (d_u + d_v)   (d = out-degree)
  * opinion transitions by the 4x4 matrix P_v(t) with rho_v = alpha_v n^-_v / n_v
  * intervention: from T_det onwards, the supportive transmissions of every
    u in the target set M are multiplied by an intervention level a in [0, 1]
      a = 0  -> hard blocking of M's supportive transmissions
      a = 1  -> natural propagation (NP)
      a = g(s_x) -> detector-informed attenuation (DIM)

Key design choice (Section 4.3 of the revision): because the item text affects the
dynamics *only* through the intervention level a, we estimate the intervention
response curve Phi(a) once per (network, T_det, K, policy) on a grid of a values,
using common random numbers (CRN) across a, policies and budgets. Any detector and
any score-to-intervention rule is then evaluated by integration
(containment_eval.py) without re-simulation.

USAGE
  python hisb_sim.py --config config.yaml --out results/response_curves.csv \
                     [--traj results/trajectories.csv] [--workers 8]

Every modelling choice that is not fixed by the original manuscript is exposed in
config.yaml and flagged there with "AUTHOR:" -- check each one against your code.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import time
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

# --------------------------------------------------------------------------------------
# Network handling
# --------------------------------------------------------------------------------------


@dataclass
class Network:
    name: str
    N: int
    src: np.ndarray  # arc tails  (int32)
    dst: np.ndarray  # arc heads  (int32)
    d: np.ndarray    # out-degree (float64)
    acc: np.ndarray  # acceptance probability per arc, d_u/(d_u+d_v)
    directed: bool


def load_network(name: str, path: str, directed: bool) -> Network:
    """Load an edge list (SNAP .txt or CSV with header). Nodes are relabelled 0..N-1.
    Undirected edges become two antiparallel arcs. Self-loops and duplicate arcs are removed."""
    pairs = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(("#", "%")):
                continue
            parts = line.replace(",", " ").replace("\t", " ").split()
            if len(parts) < 2:
                continue
            try:
                u, v = int(parts[0]), int(parts[1])
            except ValueError:  # header line
                continue
            if u != v:
                pairs.append((u, v))
    arr = np.asarray(pairs, dtype=np.int64)
    if not directed:
        arr = np.vstack([arr, arr[:, ::-1]])
    arr = np.unique(arr, axis=0)
    nodes, inv = np.unique(arr.ravel(), return_inverse=True)
    arr = inv.reshape(-1, 2)
    N = len(nodes)
    src = arr[:, 0].astype(np.int32)
    dst = arr[:, 1].astype(np.int32)
    d = np.bincount(src, minlength=N).astype(np.float64)
    acc = d[src] / (d[src] + d[dst])
    return Network(name, N, src, dst, d, acc, directed)


def network_from_networkx(G, name="synthetic") -> Network:
    """Convenience constructor used in tests."""
    import networkx as nx

    directed = G.is_directed()
    G = nx.convert_node_labels_to_integers(G)
    arr = np.asarray(list(G.edges()), dtype=np.int64)
    if not directed:
        arr = np.vstack([arr, arr[:, ::-1]])
    arr = arr[arr[:, 0] != arr[:, 1]]
    arr = np.unique(arr, axis=0)
    N = G.number_of_nodes()
    src, dst = arr[:, 0].astype(np.int32), arr[:, 1].astype(np.int32)
    d = np.bincount(src, minlength=N).astype(np.float64)
    acc = d[src] / (d[src] + d[dst])
    return Network(name, N, src, dst, d, acc, directed)


def static_rankings(net: Network, bc_samples: int | None, seed: int = 0) -> dict:
    """Node rankings for the static targeting policies (computed once per network)."""
    import networkx as nx

    G = nx.DiGraph() if net.directed else nx.Graph()
    G.add_nodes_from(range(net.N))
    G.add_edges_from(zip(net.src.tolist(), net.dst.tolist()))
    pr = nx.pagerank(G, alpha=0.85)
    k = None if (bc_samples is None or bc_samples >= net.N) else int(bc_samples)
    bc = nx.betweenness_centrality(G, k=k, seed=seed, normalized=True)
    pr_arr = np.array([pr[i] for i in range(net.N)])
    bc_arr = np.array([bc[i] for i in range(net.N)])
    return {
        "DEG": np.argsort(-net.d, kind="stable"),
        "PR": np.argsort(-pr_arr, kind="stable"),
        "BC": np.argsort(-bc_arr, kind="stable"),
    }


# --------------------------------------------------------------------------------------
# Model configuration
# --------------------------------------------------------------------------------------


@dataclass
class HISBConfig:
    beta_range: tuple = (0.2, 1.2)
    omega_range: tuple = (math.pi / 12, math.pi)
    delta_range: tuple = (math.pi / 24, math.pi / 2)
    alpha_range: tuple = (0.0, 1.0)
    A_int: float = 1.0
    n_seeds: int = 10            # AUTHOR: number of initial spreaders |S_0|
    seed_state: str = "random"   # AUTHOR: initial opinion of seeds: random (Sec. 5.2) | support
    init_rule: str = "random"    # AUTHOR: opinion of a newly informed node: random | message | support
    # NOTE: seed_state="support" together with init_rule in {"message","support"} makes the opinion
    # chain inert (n^- = 0 forever, Support absorbing) -- see Remark 1 of the revision.
    refute: bool = True          # do Questioning/Denial nodes emit refuting messages?
    T_max: int = 100             # AUTHOR
    eps: float = 1e-3            # AUTHOR: termination threshold on R(t)
    adeg_fill: str = "degree"    # ADEG budget fill rule if |active| < budget: degree | none


def sample_parameters(N, cfg: HISBConfig, rng):
    beta = rng.uniform(*cfg.beta_range, size=N)
    omega = rng.uniform(*cfg.omega_range, size=N)
    delta = rng.uniform(*cfg.delta_range, size=N)
    alpha = rng.uniform(*cfg.alpha_range, size=N)
    return beta, omega, delta, alpha


# --------------------------------------------------------------------------------------
# Targeting policies
# --------------------------------------------------------------------------------------


def select_targets(policy, net, budget, state_row, rankings, rng_pol, cfg: HISBConfig,
                   alpha=None):
    """Return the target set M (indices) of size <= budget, decided at T_det.
    alpha: per-node subjective judgement of this run (required by MJBN)."""
    if budget <= 0:
        return np.empty(0, dtype=np.int64)
    if policy == "NONE":
        return np.empty(0, dtype=np.int64)
    if policy == "RND":
        return rng_pol.permutation(net.N)[:budget]
    if policy in ("DEG", "PR", "BC"):
        return rankings[policy][:budget]
    if policy == "ADEG":
        # state-aware: highest out-degree among nodes currently in the Support state
        active = np.flatnonzero(state_row == 1)
        order = active[np.argsort(-net.d[active], kind="stable")]
        M = order[:budget]
        if len(M) < budget and cfg.adeg_fill == "degree":
            rest = rankings["DEG"][~np.isin(rankings["DEG"], M)]
            M = np.concatenate([M, rest[: budget - len(M)]])
        return M
    if policy == "MJBN":
        # nodes with the highest subjective judgement alpha_v (sampled per run)
        if alpha is None:
            raise ValueError("MJBN needs the per-node alpha of the run")
        return np.argsort(-alpha, kind="stable")[:budget]
    raise ValueError(f"unknown policy {policy}")


# --------------------------------------------------------------------------------------
# Core simulator (batched over intervention levels with common random numbers)
# --------------------------------------------------------------------------------------


def _transition(state, rho, u):
    """One Markov step for informed nodes. state, rho, u have identical shapes."""
    nxt = state.copy()
    s1 = state == 1
    s23 = (state == 2) | (state == 3)
    s4 = state == 4
    # Support row: [1-rho, rho/2, rho/2, 0]
    nxt = np.where(s1, np.where(u < 1 - rho, 1, np.where(u < 1 - rho / 2, 2, 3)), nxt)
    # Questioning / Denial rows: [(1-rho)/3, (1-rho)/3, (1-rho)/3, rho]
    q = (1 - rho) / 3
    nxt = np.where(s23, np.where(u < q, 1, np.where(u < 2 * q, 2, np.where(u < 3 * q, 3, 4))), nxt)
    # Neutral row: [0, (1-rho)/2, (1-rho)/2, rho]
    h = (1 - rho) / 2
    nxt = np.where(s4, np.where(u < h, 2, np.where(u < 2 * h, 3, 4)), nxt)
    return nxt.astype(np.int8)


def simulate_batch(net: Network, a_grid, policy, K, T_det, run_seed, cfg: HISBConfig,
                   rankings, record_traj=False):
    """Simulate one realisation for every intervention level in a_grid (CRN).

    Returns dict with arrays over the batch:
      support_final, informed_final, T_f, budget, (traj: B x (T_max+1) support fraction)
    """
    a_grid = np.asarray(a_grid, dtype=np.float64)
    B, N, nE = len(a_grid), net.N, len(net.src)
    rng_init = np.random.default_rng([run_seed, 0])
    rng_dyn = np.random.default_rng([run_seed, 1])
    rng_pol = np.random.default_rng([run_seed, 2])

    beta, omega, delta, alpha = sample_parameters(N, cfg, rng_init)
    candidates = np.flatnonzero(net.d > 0)
    seeds = rng_init.choice(candidates, size=min(cfg.n_seeds, len(candidates)), replace=False)

    state = np.zeros((B, N), dtype=np.int8)
    if cfg.seed_state == "support":
        state[:, seeds] = 1
    else:
        state[:, seeds] = rng_init.integers(1, 5, size=len(seeds))
    t0 = np.full((B, N), -1, dtype=np.int32)
    t0[:, seeds] = 0
    n_all = np.zeros((B, N))
    n_neg = np.zeros((B, N))
    h = np.ones((B, N))
    running = np.ones(B, dtype=bool)
    T_f = np.full(B, cfg.T_max, dtype=np.int32)
    support_final = np.zeros(B)
    informed_final = np.zeros(B)
    traj = np.full((B, cfg.T_max + 1), np.nan) if record_traj else None
    budget = int(math.floor(K * N))
    M = np.empty(0, dtype=np.int64)

    for t in range(cfg.T_max + 1):
        if t == T_det:
            # identical across the batch: no intervention has acted before T_det
            M = select_targets(policy, net, budget, state[0], rankings, rng_pol, cfg, alpha=alpha)
            h[:, M] = a_grid[:, None]

        informed = state > 0
        tau = np.where(informed, t - t0, 0)
        A = cfg.A_int * np.exp(-beta * tau) * np.abs(np.sin(omega * tau + delta)) * informed
        sup = state == 1
        if record_traj:
            traj[running, t] = sup[running].mean(1)

        # termination: R(t) = sum_{v in I(t)} A_v(t) d_v < eps  (or t == T_max)
        R = (A * sup * net.d).sum(1)
        stop = running & ((R < cfg.eps) | (t == cfg.T_max))
        T_f[stop] = t
        support_final[stop] = sup[stop].mean(1)
        informed_final[stop] = informed[stop].mean(1)
        running &= ~stop
        if not running.any():
            break

        # random numbers are drawn identically for every batch member (CRN)
        u_plus = rng_dyn.random(nE)
        u_minus = rng_dyn.random(nE)
        u_state = rng_dyn.random(N)
        u_init = rng_dyn.random(N)

        act = running[:, None]
        p_plus = (A * sup * h * act)[:, net.src] * net.acc           # supportive
        hit_p = u_plus[None, :] < p_plus
        rows, cols = np.nonzero(hit_p)
        a_plus = np.bincount(rows * N + net.dst[cols], minlength=B * N).reshape(B, N)
        if cfg.refute:
            ref = ((state == 2) | (state == 3))
            p_minus = (A * ref * act)[:, net.src] * net.acc           # refuting (never attenuated)
            hit_m = u_minus[None, :] < p_minus
            rows, cols = np.nonzero(hit_m)
            a_minus = np.bincount(rows * N + net.dst[cols], minlength=B * N).reshape(B, N)
        else:
            a_minus = np.zeros((B, N), dtype=np.int64)

        n_all += a_plus + a_minus
        n_neg += a_minus
        newly = (state == 0) & ((a_plus + a_minus) > 0)

        # opinion update of already-informed nodes
        rho = np.where(n_all > 0, alpha * n_neg / np.maximum(n_all, 1), 0.0)
        upd = informed & act
        nxt = _transition(state, rho, np.broadcast_to(u_state, state.shape))
        state = np.where(upd, nxt, state).astype(np.int8)

        # newly informed nodes
        if cfg.init_rule == "message":
            init = np.where(a_plus > 0, 1, 2)
        elif cfg.init_rule == "support":
            init = np.ones((B, N), dtype=np.int8)
        else:
            init = 1 + np.minimum((np.broadcast_to(u_init, (B, N)) * 4).astype(np.int8), 3)
        state = np.where(newly, init, state).astype(np.int8)
        t0 = np.where(newly, t, t0)

    return {
        "support_final": support_final,
        "informed_final": informed_final,
        "T_f": T_f,
        "budget": budget,
        "M_size": len(M),
        "traj": traj,
    }


# --------------------------------------------------------------------------------------
# Experiment runner
# --------------------------------------------------------------------------------------

_G = {}


def _init_worker(nets, rankings, cfg, a_grid, traj_runs):
    _G.update(nets=nets, rankings=rankings, cfg=cfg, a_grid=a_grid, traj_runs=traj_runs)


def _task(args):
    net_name, T_det, K, policy, run = args
    net = _G["nets"][net_name]
    rec = run < _G["traj_runs"]
    out = simulate_batch(net, _G["a_grid"], policy, K, T_det, run_seed=run,
                         cfg=_G["cfg"], rankings=_G["rankings"][net_name], record_traj=rec)
    rows = []
    for j, a in enumerate(_G["a_grid"]):
        rows.append([net_name, T_det, K, policy, run, float(a),
                     out["support_final"][j], out["informed_final"][j], int(out["T_f"][j]),
                     out["budget"], out["M_size"]])
    traj_rows = []
    if rec:
        for j, a in enumerate(_G["a_grid"]):
            for t, v in enumerate(out["traj"][j]):
                if not np.isnan(v):
                    traj_rows.append([net_name, T_det, K, policy, run, float(a), t, v])
    return rows, traj_rows


RESP_HEADER = ["network", "T_det", "K", "policy", "run", "a",
               "support_final", "informed_final", "T_f", "budget", "M_size"]
TRAJ_HEADER = ["network", "T_det", "K", "policy", "run", "a", "t", "support_frac"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--traj", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    C = yaml.safe_load(open(args.config))
    m = C["model"]
    cfg = HISBConfig(beta_range=tuple(m["beta_range"]),
                     omega_range=tuple(eval(str(x), {"pi": math.pi}) for x in m["omega_range"]),
                     delta_range=tuple(eval(str(x), {"pi": math.pi}) for x in m["delta_range"]),
                     alpha_range=tuple(m["alpha_range"]), A_int=m["A_int"],
                     n_seeds=m["n_seeds"], seed_state=m["seed_state"], init_rule=m["init_rule"],
                     refute=m["refute"], T_max=m["T_max"], eps=m["eps"],
                     adeg_fill=m["adeg_fill"])
    E = C["experiment"]
    nets, rankings = {}, {}
    for spec in C["networks"]:
        t = time.time()
        nets[spec["name"]] = load_network(spec["name"], spec["path"], spec["directed"])
        rankings[spec["name"]] = static_rankings(nets[spec["name"]], E.get("bc_samples"))
        print(f"[{spec['name']}] N={nets[spec['name']].N} arcs={len(nets[spec['name']].src)} "
              f"rankings in {time.time()-t:.1f}s", flush=True)
    a_grid = np.asarray(E["a_grid"], dtype=float)
    tasks = list(itertools.product(list(nets), E["T_det"], E["K"], E["policies"], range(E["runs"])))
    print(f"{len(tasks)} tasks x {len(a_grid)} intervention levels", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fo = open(args.out, "w", newline="")
    wo = csv.writer(fo)
    wo.writerow(RESP_HEADER)
    ft = wt = None
    if args.traj:
        ft = open(args.traj, "w", newline="")
        wt = csv.writer(ft)
        wt.writerow(TRAJ_HEADER)
    with Pool(args.workers, initializer=_init_worker,
              initargs=(nets, rankings, cfg, a_grid, E.get("traj_runs", 0))) as pool:
        for i, (rows, trows) in enumerate(pool.imap_unordered(_task, tasks, chunksize=4)):
            wo.writerows(rows)
            if wt is not None:
                wt.writerows(trows)
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(tasks)}", flush=True)
    fo.close()
    if ft:
        ft.close()


if __name__ == "__main__":
    main()
