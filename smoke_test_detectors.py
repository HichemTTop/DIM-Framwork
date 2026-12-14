#!/usr/bin/env python3
"""
smoke_test_detectors.py -- runs the complete detection pipeline on a SYNTHETIC corpus:
data_integrity -> classical -> cnnlstm -> bert (tiny random model) -> ensemble -> merge -> detection_eval.
Verifies that every step runs and that the outputs match the expected schemas. NOT results.
Takes a few minutes on a CPU.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
tmp = tempfile.mkdtemp()
rng = np.random.default_rng(0)
common = "the a of to in and is was for on that with as by at from it government people said year".split()
real_w = "senate committee minister ministry statement official percent quarter economy report agency".split()
fake_w = "shocking truth exposed secret hoax insane destroy wake bombshell coverup globalist".split()


def article(words, n):
    return " ".join(rng.choice(common + words, size=n, p=None))


rows = []
for i in range(500):
    rows.append(("Report %d" % i, "WASHINGTON (Reuters) - " + article(real_w, rng.integers(60, 200)), 1))
for i in range(500):
    rows.append(("Story %d" % i, article(fake_w, rng.integers(60, 200)) + " Featured image via Twitter", 0))
for i in range(20):  # duplicates
    rows.append(rows[i])
D = pd.DataFrame(rows, columns=["title", "text", "label"])  # card encoding: 0 = fake, 1 = real
D.insert(0, "Unnamed: 0", range(len(D)))
D.to_csv(os.path.join(tmp, "welfake.csv"), index=False)


def run(*a):
    print("$", " ".join(a[1:]), flush=True)
    r = subprocess.run([sys.executable, *a], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit("FAILED")
    return r.stdout


data, out = os.path.join(tmp, "data"), os.path.join(tmp, "train")
seeds = ["0", "1"]
run(os.path.join(HERE, "data_integrity.py"), "--csv", os.path.join(tmp, "welfake.csv"), "--outdir", data,
    "--seeds", *seeds)
T = os.path.join(HERE, "train_detectors.py")
run(T, "classical", "--data", data, "--out", out, "--seeds", *seeds)
run(T, "cnnlstm", "--data", data, "--out", out, "--seeds", *seeds, "--max_epochs", "2", "--cpu")
run(T, "bert", "--data", data, "--out", out, "--seeds", *seeds, "--tiny_random", "--epochs", "1",
    "--max_len", "64", "--batch", "16", "--cpu")
run(T, "ensemble", "--out", out, "--seeds", *seeds, "--members", "LR", "RF", "CNN-LSTM")
run(T, "merge", "--out", out)
print(run(os.path.join(HERE, "detection_eval.py"), "--pred", os.path.join(out, "predictions.csv"),
          "--out", os.path.join(tmp, "det")))

P = pd.read_csv(os.path.join(out, "predictions.csv"))
assert set(P.columns) == {"model", "seed", "item_id", "split", "y", "p_fake", "logit"}
assert set(P.model) == {"LR", "MNB", "DT", "RF", "CNN-LSTM", "BERT", "SoftVote", "MajorityVote"}
assert P.groupby(["model", "seed"]).size().nunique() == 1, "models differ in item counts"
tm = pd.read_csv(os.path.join(out, "timings.csv"))
assert len(tm) == 6 * len(seeds)
S = pd.read_csv(os.path.join(tmp, "det", "scores_calibrated.csv"))
assert S.s.between(0, 1).all()
print("timings.csv:\n", tm.to_string(index=False))
print("DETECTOR SMOKE TEST PASSED (synthetic data; not results). Outputs in", tmp)
