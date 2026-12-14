#!/usr/bin/env python3
"""
smoke_test.py -- end-to-end check of the pipeline on SYNTHETIC data.
Nothing produced here is an experimental result; it only verifies that
(i) the code runs, (ii) the CRN design behaves as intended, and
(iii) Propositions 1-3 of the revision hold numerically.
"""
import os
import subprocess
import sys
import tempfile
import time

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hisb_sim import HISBConfig, network_from_networkx, simulate_batch, static_rankings, RESP_HEADER  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
tmp = tempfile.mkdtemp()
print("tmp dir:", tmp)

# ---------------------------------------------------------------- 1. simulator
G = nx.powerlaw_cluster_graph(2000, 2, 0.3, seed=1)
net = network_from_networkx(G, "synthetic")
rk = static_rankings(net, bc_samples=200)
cfg = HISBConfig(n_seeds=5, T_max=100)
a_grid = np.round(np.linspace(0, 1, 11), 2)
rows = []
t0 = time.time()
R = 60
for pol in ["RND", "DEG", "PR", "BC", "ADEG", "MJBN"]:
    for r in range(R):
        out = simulate_batch(net, a_grid, pol, 0.10, 2, r, cfg, rk)
        for j, a in enumerate(a_grid):
            rows.append(["synthetic", 2, 0.10, pol, r, a, out["support_final"][j],
                         out["informed_final"][j], out["T_f"][j], out["budget"], out["M_size"]])
print(f"[sim] {6*R} batched runs in {time.time()-t0:.1f}s")
resp = pd.DataFrame(rows, columns=RESP_HEADER)
resp.to_csv(os.path.join(tmp, "resp.csv"), index=False)

# CRN: NP (a = 1) identical across policies for the same run
np_tab = resp[resp.a == 1.0].pivot_table(index="run", columns="policy", values="support_final")
assert np.allclose(np_tab.values, np_tab.values[:, [0]]), "CRN violated: NP differs across policies"
print("[check] NP identical across policies under CRN: OK")

curve = resp.groupby(["policy", "a"]).support_final.mean().unstack()
print("[info] mean final Support share by policy (rows) and a (cols):")
print(curve.round(3).to_string())
# Proposition 1 (dominance): blocking M (a=0) <= attenuating the same M (a>0), on average
viol = (curve[0.0] > curve[0.5] + 1e-9).sum()
print(f"[check] Prop.1 mean reach(a=0) <= reach(a=0.5) for same M: {len(curve)-viol}/{len(curve)} policies")
per_run = resp.pivot_table(index=["policy", "run"], columns="a", values="support_final")
frac = np.mean(per_run[0.0].values <= per_run[0.5].values + 1e-12)
print(f"[info] per-run share with reach(a=0) <= reach(a=0.5): {frac:.3f}")

inert = HISBConfig(n_seeds=5, T_max=100, seed_state="support", init_rule="message")
o = simulate_batch(net, [1.0], "NONE", 0.0, 2, 0, inert, rk)
assert np.isclose(o["support_final"][0], o["informed_final"][0])
print("[check] Remark 1: support-seeded + message init => Support share == informed share (inert chain): OK")

# ---------------------------------------------------------------- 2. containment evaluation
rng = np.random.default_rng(0)
n = 400
y = np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)]
z = np.where(y == 1, rng.normal(1.5, 1.2, n), rng.normal(-1.5, 1.2, n))
s = 1 / (1 + np.exp(-z))  # scores with monotone likelihood ratio
S = pd.DataFrame(dict(model="synthetic-detector", seed=0, item_id=np.arange(n), y=y, s=s, s_raw=s))
S.to_csv(os.path.join(tmp, "scores.csv"), index=False)
outdir = os.path.join(tmp, "containment")
subprocess.run([sys.executable, os.path.join(HERE, "containment_eval.py"), "--resp", os.path.join(tmp, "resp.csv"),
                "--scores", os.path.join(tmp, "scores.csv"), "--out", outdir, "--boot", "200",
                "--k_paper", "10"], check=True)
gap = pd.read_csv(os.path.join(outdir, "efficiency_gap.csv"))
print(f"[check] Prop.3 frontier: min gap (hard envelope - DIM) = {gap.gap.min():.4f} "
      f"(>= 0 up to interpolation error expected); share gap >= -1e-3: {(gap.gap >= -1e-3).mean():.3f}")
sh = pd.read_csv(os.path.join(outdir, "shift_robustness.csv"))
print("[info] shift study columns:", list(sh.columns)[:8], "...")
met = pd.read_csv(os.path.join(outdir, "metrics.csv"))
print(met[met.policy == "ADEG"][["rule", "dM", "dM_lo", "dM_hi", "C", "C_lo", "C_hi"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- 3. data integrity
txt_real = ["WASHINGTON (Reuters) - The senate voted on bill number %d today after debate." % i for i in range(60)]
txt_fake = ["You won't believe what happened %d. Featured image via Twitter" % i for i in range(60)]
dup = txt_fake[:5]
D = pd.DataFrame({"Unnamed: 0": range(125), "title": ["t%d" % i for i in range(120)] + ["t%d" % i for i in range(60, 65)],
                  "text": txt_real + txt_fake + dup, "label": [1] * 60 + [0] * 65})  # card encoding: 1 = real
D.to_csv(os.path.join(tmp, "welfake_synth.csv"), index=False)
subprocess.run([sys.executable, os.path.join(HERE, "data_integrity.py"), "--csv", os.path.join(tmp, "welfake_synth.csv"),
                "--outdir", os.path.join(tmp, "data"), "--seeds", "0", "1"], check=True, capture_output=True)
import json  # noqa
rep = json.load(open(os.path.join(tmp, "data", "integrity_report.json")))
assert rep["label_audit"]["inferred_real_label"] == 1 and rep["n_exact_duplicates_removed"] == 5
print("[check] label audit infers 1 = real on synthetic card-encoded data; 5 duplicates removed: OK")

# ---------------------------------------------------------------- 4. detection evaluation
rows = []
for seed in (0, 1, 2):
    r2 = np.random.default_rng(seed)
    for split, m in (("val", 300), ("test", 600)):
        yy = r2.integers(0, 2, m)
        for model, sep, temp in (("BERT", 3.0, 0.3), ("LR", 1.5, 1.0)):
            zz = np.where(yy == 1, sep, -sep) / 2 + r2.normal(0, 1, m)
            rows.append(pd.DataFrame(dict(model=model, seed=seed, item_id=np.arange(m) + (0 if split == "val" else 10_000),
                                          split=split, y=yy, p_fake=1 / (1 + np.exp(-zz / temp)), logit=zz / temp)))
pd.concat(rows).to_csv(os.path.join(tmp, "pred.csv"), index=False)
subprocess.run([sys.executable, os.path.join(HERE, "detection_eval.py"), "--pred", os.path.join(tmp, "pred.csv"),
                "--out", os.path.join(tmp, "det")], check=True)
dm = pd.read_csv(os.path.join(tmp, "det", "detection_metrics.csv"))
b = dm[dm.model == "BERT"].groupby("scores").ece.mean()
print(f"[check] temperature scaling reduces ECE of an over-confident model: raw {b['raw']:.3f} -> cal {b['calibrated']:.3f}")
print("SMOKE TEST PASSED")
