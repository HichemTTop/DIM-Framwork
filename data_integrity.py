#!/usr/bin/env python3
"""
data_integrity.py -- WELFake integrity protocol (Section 5.1 of the revision).

Steps
  1. Load WELFake_Dataset.csv (columns: [index], title, text, label) and drop empty records.
  2. LABEL-ENCODING AUDIT. The dataset card states 0 = fake, 1 = real; the manuscript states the
     opposite. We test empirically: WELFake's Reuters-sourced articles (ISOT "True" subset) carry a
     dateline such as "WASHINGTON (Reuters) - ". Their majority label identifies the REAL class.
  3. Strip known source artefacts that let a classifier identify the outlet rather than the
     veracity (Reuters datelines, "Featured image via ...", "21st Century Wire", bare URLs, @handles).
  4. Exact de-duplication on normalised title+text; records with identical text but conflicting
     labels are removed entirely.
  5. Near-duplicate clustering (MinHash LSH, 5-word shingles, Jaccard >= 0.9).
  6. Group-aware stratified splits (train/val/test = 70/10/20) for several seeds: no duplicate
     cluster crosses a split boundary. One split file is shared by EVERY model.

Outputs
  welfake_clean.csv       item_id, title, text, text_clean, y (1 = fake), group_id
  splits.csv              item_id, seed, split  (train | val | test)
  integrity_report.json   counts removed at each step, label audit, class balance per split

USAGE
  python data_integrity.py --csv WELFake_Dataset.csv --outdir data/ [--seeds 0 1 2 3 4]
       [--fake_label auto|0|1] [--no_strip] [--jaccard 0.9]
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REUTERS_DATELINE = re.compile(r"^\s*[A-Z][A-Za-z .,/'()-]{0,80}\(Reuters\)\s*[-–—]\s*")
ARTEFACTS = [
    REUTERS_DATELINE,
    re.compile(r"\(Reuters\)"),
    re.compile(r"Featured image via[^\n]*$", re.I | re.M),
    re.compile(r"21st Century Wire", re.I),
    re.compile(r"https?://\S+|www\.\S+"),
    re.compile(r"(?<!\w)@\w+"),
    re.compile(r"pic\.twitter\.com/\S+"),
]


def normalise(t: str) -> str:
    return re.sub(r"\s+", " ", str(t).lower()).strip()


def strip_artefacts(t: str) -> str:
    for rx in ARTEFACTS:
        t = rx.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def label_audit(df: pd.DataFrame) -> dict:
    reuters = df["text"].str.match(REUTERS_DATELINE)
    dist = df.loc[reuters, "label"].value_counts().to_dict()
    total = int(reuters.sum())
    real_label = max(dist, key=dist.get) if dist else None
    return {"n_reuters_dateline": total,
            "label_counts_among_reuters": {str(k): int(v) for k, v in dist.items()},
            "inferred_real_label": None if real_label is None else int(real_label),
            "inferred_fake_label": None if real_label is None else int(1 - real_label),
            "purity": None if not total else round(max(dist.values()) / total, 4)}


def near_dup_groups(texts, jaccard=0.9, num_perm=128, shingle=5):
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        print("datasketch not installed: near-duplicate step skipped (exact duplicates only)")
        return np.arange(len(texts))
    lsh = MinHashLSH(threshold=jaccard, num_perm=num_perm)
    mhs = []
    for i, t in enumerate(texts):
        w = t.split()
        sh = {" ".join(w[j:j + shingle]) for j in range(max(1, len(w) - shingle + 1))}
        m = MinHash(num_perm=num_perm)
        for s in sh:
            m.update(s.encode("utf8"))
        lsh.insert(str(i), m)
        mhs.append(m)
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, m in enumerate(mhs):
        for j in lsh.query(m):
            a, b = find(i), find(int(j))
            if a != b:
                parent[b] = a
    return np.array([find(i) for i in range(len(texts))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fake_label", default="auto")
    ap.add_argument("--no_strip", action="store_true")
    ap.add_argument("--jaccard", type=float, default=0.9)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rep = {}

    df = pd.read_csv(args.csv)
    df = df.rename(columns={c: c.strip().lower() for c in df.columns})
    rep["n_raw_rows"] = len(df)
    df = df.dropna(subset=["text", "label"])
    df["title"] = df.get("title", "").fillna("")
    df = df[df["text"].str.strip().str.len() > 0]
    rep["n_after_dropna"] = len(df)
    rep["label_counts_raw"] = {str(k): int(v) for k, v in df["label"].value_counts().items()}

    # 2. label audit
    audit = label_audit(df)
    rep["label_audit"] = audit
    if args.fake_label == "auto":
        fake = audit["inferred_fake_label"]
        if fake is None:
            raise SystemExit("cannot infer label encoding automatically; pass --fake_label")
    else:
        fake = int(args.fake_label)
    rep["fake_label_used"] = fake
    df["y"] = (df["label"].astype(int) == fake).astype(int)  # y = 1 means misinformation

    # 3. artefacts
    df["text_clean"] = df["text"] if args.no_strip else df["text"].map(strip_artefacts)
    df["title_clean"] = df["title"] if args.no_strip else df["title"].map(strip_artefacts)

    # 4. exact duplicates
    key = (df["title_clean"].map(normalise) + " || " + df["text_clean"].map(normalise))
    df["_key"] = key
    conflict = df.groupby("_key")["y"].nunique()
    bad = set(conflict[conflict > 1].index)
    rep["n_conflicting_label_records"] = int(df["_key"].isin(bad).sum())
    df = df[~df["_key"].isin(bad)]
    n_before = len(df)
    df = df.drop_duplicates("_key")
    rep["n_exact_duplicates_removed"] = n_before - len(df)

    # 5. near duplicates -> groups
    df = df.reset_index(drop=True)
    df["group_id"] = near_dup_groups(df["text_clean"].map(normalise).tolist(), jaccard=args.jaccard)
    rep["n_near_duplicate_groups_gt1"] = int((df["group_id"].value_counts() > 1).sum())
    df["item_id"] = np.arange(len(df))
    rep["n_final"] = len(df)
    rep["fake_share_final"] = round(float(df["y"].mean()), 4)

    # 6. group-aware stratified splits: 10 folds -> 2 test, 1 val, 7 train
    split_rows, balance = [], {}
    for seed in args.seeds:
        sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
        fold = np.empty(len(df), dtype=int)
        for f, (_, idx) in enumerate(sgkf.split(df, df["y"], df["group_id"])):
            fold[idx] = f
        split = np.where(fold < 2, "test", np.where(fold == 2, "val", "train"))
        for i, sp in zip(df["item_id"], split):
            split_rows.append((i, seed, sp))
        balance[str(seed)] = {sp: {"n": int((split == sp).sum()),
                                   "fake_share": round(float(df["y"][split == sp].mean()), 4)}
                              for sp in ("train", "val", "test")}
        g_tr = set(df["group_id"][split == "train"])
        g_te = set(df["group_id"][split == "test"])
        assert not (g_tr & g_te), "duplicate cluster crosses train/test"
    rep["splits"] = balance

    df[["item_id", "title", "text", "title_clean", "text_clean", "y", "group_id"]].to_csv(
        os.path.join(args.outdir, "welfake_clean.csv"), index=False)
    pd.DataFrame(split_rows, columns=["item_id", "seed", "split"]).to_csv(
        os.path.join(args.outdir, "splits.csv"), index=False)
    json.dump(rep, open(os.path.join(args.outdir, "integrity_report.json"), "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
