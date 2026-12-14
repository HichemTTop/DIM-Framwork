#!/usr/bin/env python3
"""
train_detectors.py -- Trains every detector of the revised manuscript (Section 5.1, Table 3/4)
on the integrity-controlled WELFake splits and exports predictions for detection_eval.py.

Sub-commands (run in this order; each one can run on a different machine):
  classical  TF-IDF + LR / MNB / DT / RF, hyper-parameters selected on validation F1   (CPU)
  cnnlstm    CNN-LSTM in PyTorch, early stopping on validation F1                      (CPU ok, GPU faster)
  bert       fine-tuned bert-base-uncased, early stopping on validation F1             (GPU recommended)
  ensemble   soft vote (mean of calibrated member probabilities) and majority vote
  merge      concatenate all per-model prediction files into predictions.csv

Inputs : data/welfake_clean.csv and data/splits.csv (from data_integrity.py)
Outputs: <out>/preds/predictions_<model>_seed<k>.csv   model,seed,item_id,split,y,p_fake,logit
         <out>/hparams/<model>_seed<k>.json            selected hyper-parameters and validation scores
         <out>/timings.csv                             train time, inference time per 1k items, peak memory
         <out>/predictions.csv                         (merge) -> input of detection_eval.py

Examples
  python train_detectors.py classical --data data/ --out results/train/ --seeds 0 1 2 3 4
  python train_detectors.py cnnlstm   --data data/ --out results/train/ --seeds 0 1 2 3 4
  python train_detectors.py bert      --data data/ --out results/train/ --seeds 0 1 2 3 4
  python train_detectors.py ensemble  --out results/train/ --seeds 0 1 2 3 4 --members LR RF CNN-LSTM
  python train_detectors.py merge     --out results/train/
"""
from __future__ import annotations

import argparse
import copy
import csv
import glob
import json
import os
import random
import re
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

# ======================================================================================
# Common utilities
# ======================================================================================


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_split(data_dir: str, seed: int):
    df = pd.read_csv(os.path.join(data_dir, "welfake_clean.csv"))
    sp = pd.read_csv(os.path.join(data_dir, "splits.csv"))
    sp = sp[sp.seed == seed][["item_id", "split"]]
    df = df.merge(sp, on="item_id", how="inner")
    df["input"] = (df["title_clean"].fillna("").astype(str) + ". " + df["text_clean"].fillna("").astype(str)).str.strip()
    parts = {k: df[df.split == k].reset_index(drop=True) for k in ("train", "val", "test")}
    if any(len(v) == 0 for v in parts.values()):
        raise SystemExit(f"seed {seed}: empty split -- run data_integrity.py with this seed")
    return parts


def peak_rss_mb() -> float:
    """Peak resident memory of this process in MB (Linux, macOS and Windows)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return float("nan")
        return counters.PeakWorkingSetSize / (1024.0 * 1024.0)  # bytes -> MB

    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)  # macOS: bytes -> MB
    return rss / 1024.0  # Linux: KB -> MB


def write_preds(out: str, model: str, seed: int, parts: dict, p: dict, logit: dict | None = None):
    os.makedirs(os.path.join(out, "preds"), exist_ok=True)
    rows = []
    for split in ("val", "test"):
        d = parts[split]
        rows.append(pd.DataFrame(dict(model=model, seed=seed, item_id=d.item_id.to_numpy(), split=split,
                                      y=d.y.to_numpy(), p_fake=np.asarray(p[split], float),
                                      logit=np.asarray(logit[split], float) if logit else np.nan)))
    pd.concat(rows).to_csv(os.path.join(out, "preds", f"predictions_{model}_seed{seed}.csv"), index=False)


def write_json(out: str, model: str, seed: int, obj: dict):
    os.makedirs(os.path.join(out, "hparams"), exist_ok=True)
    with open(os.path.join(out, "hparams", f"{model}_seed{seed}.json"), "w") as fh:
        json.dump(obj, fh, indent=2, default=str)


def log_timing(out: str, **row):
    path = os.path.join(out, "timings.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "seed", "device", "train_seconds",
                                           "infer_seconds_per_1k", "peak_rss_mb", "peak_gpu_mb"])
        if new:
            w.writeheader()
        w.writerow(row)


def f1_at_half(y, p):
    return f1_score(y, (np.asarray(p) >= 0.5).astype(int))


# ======================================================================================
# 1. Classical models
# ======================================================================================

CLASSICAL_GRIDS = {
    "LR": [{"C": c} for c in (0.1, 1.0, 10.0)],
    "MNB": [{"alpha": a} for a in (0.01, 0.1, 1.0)],
    "DT": [{"max_depth": d} for d in (10, 30, None)],
    "RF": [{"max_depth": d} for d in (None, 50)],
}


def make_classical(name, hp, seed):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.tree import DecisionTreeClassifier

    if name == "LR":
        return LogisticRegression(C=hp["C"], max_iter=2000, solver="liblinear", random_state=seed)
    if name == "MNB":
        return MultinomialNB(alpha=hp["alpha"])
    if name == "DT":
        return DecisionTreeClassifier(max_depth=hp["max_depth"], random_state=seed)
    if name == "RF":
        return RandomForestClassifier(n_estimators=300, max_depth=hp["max_depth"], n_jobs=-1, random_state=seed)
    raise ValueError(name)


def cmd_classical(args):
    from sklearn.feature_extraction.text import TfidfVectorizer

    for seed in args.seeds:
        set_seed(seed)
        parts = load_split(args.data, seed)
        t0 = time.time()
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=5, max_df=0.7,
                              sublinear_tf=True, lowercase=True, strip_accents="unicode")
        Xtr = vec.fit_transform(parts["train"].input)
        Xva, Xte = vec.transform(parts["val"].input), vec.transform(parts["test"].input)
        t_vec = time.time() - t0
        for name in args.models:
            best = None
            grid_log = []
            t1 = time.time()
            for hp in CLASSICAL_GRIDS[name]:
                clf = make_classical(name, hp, seed).fit(Xtr, parts["train"].y)
                f1 = f1_at_half(parts["val"].y, clf.predict_proba(Xva)[:, 1])
                grid_log.append({**hp, "val_f1": f1})
                if best is None or f1 > best[0]:
                    best = (f1, hp, clf)
            train_s = time.time() - t1 + t_vec
            clf = best[2]
            t2 = time.time()
            p_te = clf.predict_proba(Xte)[:, 1]
            infer = (time.time() - t2) / len(p_te) * 1000
            p_va = clf.predict_proba(Xva)[:, 1]
            write_preds(args.out, name, seed, parts, {"val": p_va, "test": p_te})
            write_json(args.out, name, seed, {"selected": best[1], "val_f1": best[0], "grid": grid_log,
                                              "tfidf": vec.get_params()})
            log_timing(args.out, model=name, seed=seed, device="cpu", train_seconds=round(train_s, 2),
                       infer_seconds_per_1k=round(infer, 4), peak_rss_mb=round(peak_rss_mb(), 1), peak_gpu_mb="")
            print(f"[{name} seed {seed}] val F1 {best[0]:.4f} with {best[1]}", flush=True)


# ======================================================================================
# 2. CNN-LSTM
# ======================================================================================

TOKEN_RX = re.compile(r"[a-z0-9']+")


def tokenize(text):
    return TOKEN_RX.findall(str(text).lower())


def build_vocab(texts, max_size, min_freq):
    cnt = Counter()
    for t in texts:
        cnt.update(tokenize(t))
    words = [w for w, c in cnt.most_common(max_size) if c >= min_freq]
    return {w: i + 2 for i, w in enumerate(words)}  # 0 = PAD, 1 = UNK


def encode(texts, vocab, max_len):
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    lens = np.zeros(len(texts), dtype=np.int64)
    for i, t in enumerate(texts):
        tok = [vocab.get(w, 1) for w in tokenize(t)[:max_len]] or [1]
        ids[i, :len(tok)] = tok
        lens[i] = len(tok)
    return ids, lens


def cnnlstm_model(vocab_size, cfg):
    import torch
    import torch.nn as nn

    class CNNLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, cfg["emb_dim"], padding_idx=0)
            self.drop_e = nn.Dropout(cfg["emb_dropout"])
            self.conv = nn.Conv1d(cfg["emb_dim"], cfg["filters"], cfg["kernel"], padding=cfg["kernel"] // 2)
            self.pool = nn.MaxPool1d(cfg["pool"])
            self.lstm = nn.LSTM(cfg["filters"], cfg["lstm_units"], batch_first=True)
            self.drop = nn.Dropout(cfg["dropout"])
            self.out = nn.Linear(cfg["lstm_units"], 1)

        def forward(self, ids, lens):
            x = self.drop_e(self.emb(ids)).transpose(1, 2)          # B x E x L
            x = self.pool(torch.relu(self.conv(x))).transpose(1, 2)  # B x L/p x F
            plen = torch.clamp(lens // cfg["pool"], min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, plen, batch_first=True, enforce_sorted=False)
            _, (h, _) = self.lstm(packed)
            return self.out(self.drop(h[-1])).squeeze(-1)           # logit of the fake class

    return CNNLSTM()


CNNLSTM_CFG = dict(vocab_size=50000, min_freq=2, max_len=500, emb_dim=128, emb_dropout=0.2, filters=128,
                   kernel=5, pool=2, lstm_units=128, dropout=0.3, lr=1e-3, batch=64, max_epochs=10, patience=2)


def predict_logits(model, ids, lens, batch, device):
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), batch):
            out.append(model(torch.from_numpy(ids[i:i + batch]).to(device),
                             torch.from_numpy(lens[i:i + batch]).to(device)).float().cpu().numpy())
    return np.concatenate(out)


def cmd_cnnlstm(args):
    import torch

    cfg = dict(CNNLSTM_CFG)
    if args.max_epochs:
        cfg["max_epochs"] = args.max_epochs
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    for seed in args.seeds:
        set_seed(seed)
        parts = load_split(args.data, seed)
        vocab = build_vocab(parts["train"].input, cfg["vocab_size"], cfg["min_freq"])
        enc = {k: encode(parts[k].input.tolist(), vocab, cfg["max_len"]) for k in parts}
        ytr = parts["train"].y.to_numpy().astype(np.float32)
        model = cnnlstm_model(len(vocab) + 2, cfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        lossf = torch.nn.BCEWithLogitsLoss()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        g = torch.Generator().manual_seed(seed)
        best, bad, hist = None, 0, []
        t0 = time.time()
        for ep in range(cfg["max_epochs"]):
            model.train()
            perm = torch.randperm(len(ytr), generator=g).numpy()
            for i in range(0, len(perm), cfg["batch"]):
                b = perm[i:i + cfg["batch"]]
                ids = torch.from_numpy(enc["train"][0][b]).to(device)
                lens = torch.from_numpy(enc["train"][1][b]).to(device)
                loss = lossf(model(ids, lens), torch.from_numpy(ytr[b]).to(device))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            z_va = predict_logits(model, *enc["val"], 256, device)
            f1 = f1_at_half(parts["val"].y, 1 / (1 + np.exp(-z_va)))
            hist.append({"epoch": ep + 1, "val_f1": f1})
            print(f"[CNN-LSTM seed {seed}] epoch {ep+1} val F1 {f1:.4f}", flush=True)
            if best is None or f1 > best[0]:
                best, bad = (f1, ep + 1, copy.deepcopy(model.state_dict())), 0
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
        train_s = time.time() - t0
        model.load_state_dict(best[2])
        z_va = predict_logits(model, *enc["val"], 256, device)
        t1 = time.time()
        z_te = predict_logits(model, *enc["test"], 256, device)
        infer = (time.time() - t1) / len(z_te) * 1000
        sig = lambda z: 1 / (1 + np.exp(-z))
        write_preds(args.out, "CNN-LSTM", seed, parts, {"val": sig(z_va), "test": sig(z_te)},
                    {"val": z_va, "test": z_te})
        write_json(args.out, "CNN-LSTM", seed, {"config": cfg, "vocab_size": len(vocab) + 2,
                                                "best_epoch": best[1], "val_f1": best[0], "history": hist})
        log_timing(args.out, model="CNN-LSTM", seed=seed, device=device, train_seconds=round(train_s, 2),
                   infer_seconds_per_1k=round(infer, 4), peak_rss_mb=round(peak_rss_mb(), 1),
                   peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1) if device == "cuda" else "")


# ======================================================================================
# 3. BERT
# ======================================================================================

BERT_CFG = dict(model_name="bert-base-uncased", max_len=512, lr=2e-5, weight_decay=0.01, warmup=0.1,
                batch=16, grad_accum=1, epochs=3, eval_batch=64, grad_ckpt=False)

# GPUs below this size (GB) get a memory-saving setup automatically: the same effective batch
# (batch * grad_accum = 16) split into micro-batches, gradient checkpointing and a smaller eval batch.
# Optimisation is unchanged up to floating-point noise; only speed and memory differ.
SMALL_GPU_GB = 10
SMALL_GPU_CFG = dict(batch=4, grad_accum=4, eval_batch=8, grad_ckpt=True)


def tiny_bert(train_texts, out_dir):
    """Randomly initialised miniature BERT with a vocabulary built from the data.
    ONLY for offline smoke tests -- never for reported results."""
    from transformers import BertConfig, BertForSequenceClassification
    try:
        from transformers import BertTokenizerFast as Tok
    except ImportError:  # transformers >= 5 may expose only BertTokenizer
        from transformers import BertTokenizer as Tok
    cnt = Counter()
    for t in train_texts:
        cnt.update(tokenize(t))
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [w for w, _ in cnt.most_common(3000)]
    os.makedirs(out_dir, exist_ok=True)
    vf = os.path.join(out_dir, "vocab.txt")
    with open(vf, "w") as fh:
        fh.write("\n".join(vocab))
    import inspect

    params = inspect.signature(Tok.__init__).parameters
    if "vocab" in params:  # transformers >= 5
        tok = Tok(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    else:                  # transformers 4.x
        tok = Tok(vocab_file=vf, do_lower_case=True)
    if len(tok) < len(vocab):
        raise RuntimeError("tiny tokenizer did not load its vocabulary")
    conf = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                      intermediate_size=64, max_position_embeddings=512, num_labels=2)
    return tok, BertForSequenceClassification(conf)


def bert_batches(enc_ids, order, batch, pad_id):
    import torch

    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        seqs = [enc_ids[j] for j in idx]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for k, s in enumerate(seqs):
            ids[k, :len(s)] = torch.tensor(s)
            att[k, :len(s)] = 1
        yield idx, ids, att


def bert_logits(model, enc_ids, batch, pad_id, device, amp_dtype):
    import torch

    model.eval()
    order = np.argsort([len(s) for s in enc_ids])  # length-sorted for speed; restored below
    out = np.zeros((len(enc_ids), 2), dtype=np.float32)
    with torch.no_grad():
        for idx, ids, att in bert_batches(enc_ids, order, batch, pad_id):
            with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
                lg = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
            out[idx] = lg.float().cpu().numpy()
    return out


def cmd_bert(args):
    import torch
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import LambdaLR

    cfg = dict(BERT_CFG)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cuda" and not args.no_auto_fit:
        gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        if gpu_gb < SMALL_GPU_GB:
            cfg.update(SMALL_GPU_CFG)
            print(f"[BERT] {gpu_gb:.1f} GB GPU: micro-batch {cfg['batch']} x grad_accum {cfg['grad_accum']}, "
                  f"gradient checkpointing, eval batch {cfg['eval_batch']} "
                  f"(--no_auto_fit to disable)", flush=True)
    for k in ("model_name", "max_len", "lr", "batch", "grad_accum", "epochs", "eval_batch"):
        if getattr(args, k, None) is not None:
            cfg[k] = getattr(args, k)
    if args.grad_ckpt:
        cfg["grad_ckpt"] = True
    amp_dtype = None
    if device == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for seed in args.seeds:
        set_seed(seed)
        parts = load_split(args.data, seed)
        if args.tiny_random:
            tok, model = tiny_bert(parts["train"].input, os.path.join(args.out, "tiny_bert_vocab"))
            cfg["model_name"] = "TINY-RANDOM (smoke test only)"
        else:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(cfg["model_name"])
            model = AutoModelForSequenceClassification.from_pretrained(cfg["model_name"], num_labels=2)
        if cfg["grad_ckpt"]:
            model.gradient_checkpointing_enable()
        model.to(device)
        enc = {k: tok(parts[k].input.tolist(), truncation=True, max_length=cfg["max_len"])["input_ids"]
               for k in parts}
        pad_id = tok.pad_token_id
        no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
        groups = [{"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
                   "weight_decay": cfg["weight_decay"]},
                  {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)],
                   "weight_decay": 0.0}]
        opt = AdamW(groups, lr=cfg["lr"])
        steps_per_epoch = int(np.ceil(len(enc["train"]) / (cfg["batch"] * cfg["grad_accum"])))
        total = steps_per_epoch * cfg["epochs"]
        warm = int(cfg["warmup"] * total)
        sched = LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm
                         else max(0.0, (total - s) / max(1, total - warm)))
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
        ytr = torch.tensor(parts["train"].y.to_numpy(), dtype=torch.long)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        g = np.random.default_rng(seed)
        best, hist = None, []
        t0 = time.time()
        for ep in range(cfg["epochs"]):
            model.train()
            order = g.permutation(len(enc["train"]))
            opt.zero_grad()
            for step, (idx, ids, att) in enumerate(bert_batches(enc["train"], order, cfg["batch"], pad_id)):
                with torch.autocast(device_type=device, dtype=amp_dtype, enabled=amp_dtype is not None):
                    out = model(input_ids=ids.to(device), attention_mask=att.to(device),
                                labels=ytr[idx].to(device))
                    loss = out.loss / cfg["grad_accum"]
                scaler.scale(loss).backward()
                if (step + 1) % cfg["grad_accum"] == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                    sched.step()
                if step % 200 == 0:
                    print(f"[BERT seed {seed}] epoch {ep+1} step {step} loss {loss.item()*cfg['grad_accum']:.4f}",
                          flush=True)
            lg = bert_logits(model, enc["val"], cfg["eval_batch"], pad_id, device, amp_dtype)
            f1 = f1_at_half(parts["val"].y, torch.softmax(torch.tensor(lg), -1)[:, 1].numpy())
            hist.append({"epoch": ep + 1, "val_f1": f1})
            print(f"[BERT seed {seed}] epoch {ep+1} val F1 {f1:.4f}", flush=True)
            if best is None or f1 > best[0]:
                best = (f1, ep + 1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        train_s = time.time() - t0
        model.load_state_dict(best[2])
        lg_va = bert_logits(model, enc["val"], cfg["eval_batch"], pad_id, device, amp_dtype)
        t1 = time.time()
        lg_te = bert_logits(model, enc["test"], cfg["eval_batch"], pad_id, device, amp_dtype)
        infer = (time.time() - t1) / len(lg_te) * 1000
        sm = lambda z: torch.softmax(torch.tensor(z), -1)[:, 1].numpy()
        write_preds(args.out, "BERT", seed, parts, {"val": sm(lg_va), "test": sm(lg_te)},
                    {"val": lg_va[:, 1] - lg_va[:, 0], "test": lg_te[:, 1] - lg_te[:, 0]})
        trunc = float(np.mean([len(s) >= cfg["max_len"] for s in enc["train"]]))
        write_json(args.out, "BERT", seed, {"config": cfg, "best_epoch": best[1], "val_f1": best[0],
                                            "history": hist, "share_train_truncated": trunc,
                                            "amp": str(amp_dtype)})
        log_timing(args.out, model="BERT", seed=seed, device=device, train_seconds=round(train_s, 2),
                   infer_seconds_per_1k=round(infer, 4), peak_rss_mb=round(peak_rss_mb(), 1),
                   peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1) if device == "cuda" else "")
        del model, opt, sched, scaler, best
        if device == "cuda":
            torch.cuda.empty_cache()


# ======================================================================================
# 4. Ensembles
# ======================================================================================


def cmd_ensemble(args):
    from detection_eval import fit_calibrator, logit as lgt

    for seed in args.seeds:
        frames = {}
        for m in args.members:
            f = os.path.join(args.out, "preds", f"predictions_{m}_seed{seed}.csv")
            if not os.path.exists(f):
                raise SystemExit(f"missing {f}: train member {m} first")
            frames[m] = pd.read_csv(f).sort_values(["split", "item_id"]).reset_index(drop=True)
        ref = frames[args.members[0]][["split", "item_id", "y"]]
        cal = {}
        for m, d in frames.items():
            if not d[["split", "item_id"]].equals(ref[["split", "item_id"]]):
                raise SystemExit(f"seed {seed}: member {m} has different items")
            v = d[d.split == "val"]
            has_z = d["logit"].notna().all()
            z_all = d["logit"].to_numpy() if has_z else lgt(d["p_fake"].to_numpy())
            z_val = v["logit"].to_numpy() if has_z else lgt(v["p_fake"].to_numpy())
            f, _ = fit_calibrator("temperature" if has_z else "platt", z_val, v.y.to_numpy(), v.p_fake.to_numpy())
            cal[m] = np.clip(f(z_all, d["p_fake"].to_numpy()), 0, 1)
        P = np.vstack([cal[m] for m in args.members])
        parts = {s: ref[ref.split == s].reset_index(drop=True) for s in ("val", "test")}
        soft = P.mean(0)
        votes = (P >= 0.5).mean(0)  # fraction of members voting "fake"; >= 0.5 -> fake
        for name, p in (("SoftVote", soft), ("MajorityVote", votes)):
            pv = p[(ref.split == "val").to_numpy()]
            pt = p[(ref.split == "test").to_numpy()]
            write_preds(args.out, name, seed, parts, {"val": pv, "test": pt})
            write_json(args.out, name, seed, {"members": args.members, "member_calibration": "temperature if logits "
                                              "else Platt, fitted on validation",
                                              "val_f1": f1_at_half(parts["val"].y, pv)})
        print(f"[ensembles seed {seed}] members {args.members}", flush=True)


def cmd_merge(args):
    files = sorted(glob.glob(os.path.join(args.out, "preds", "predictions_*_seed*.csv")))
    if not files:
        raise SystemExit("no prediction files found")
    df = pd.concat([pd.read_csv(f) for f in files])
    path = os.path.join(args.out, "predictions.csv")
    df.to_csv(path, index=False)
    print(f"merged {len(files)} files -> {path}:", df.groupby("model").seed.nunique().to_dict())


# ======================================================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("classical", "cnnlstm", "bert", "ensemble", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        if name != "merge":
            p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
        if name in ("classical", "cnnlstm", "bert"):
            p.add_argument("--data", required=True)
        if name == "classical":
            p.add_argument("--models", nargs="+", default=["LR", "MNB", "DT", "RF"])
        if name in ("cnnlstm", "bert"):
            p.add_argument("--cpu", action="store_true")
        if name == "cnnlstm":
            p.add_argument("--max_epochs", type=int, default=None)
        if name == "bert":
            p.add_argument("--model_name", default=None)
            p.add_argument("--max_len", type=int, default=None)
            p.add_argument("--lr", type=float, default=None)
            p.add_argument("--batch", type=int, default=None)
            p.add_argument("--grad_accum", type=int, default=None)
            p.add_argument("--epochs", type=int, default=None)
            p.add_argument("--eval_batch", type=int, default=None)
            p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing (less memory, slower)")
            p.add_argument("--no_auto_fit", action="store_true",
                           help="do not auto-shrink batch / enable checkpointing on GPUs under 10 GB")
            p.add_argument("--tiny_random", action="store_true",
                           help="random miniature BERT for offline smoke tests (never for results)")
        if name == "ensemble":
            p.add_argument("--members", nargs="+", default=["LR", "RF", "CNN-LSTM"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    {"classical": cmd_classical, "cnnlstm": cmd_cnnlstm, "bert": cmd_bert,
     "ensemble": cmd_ensemble, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
