# Revision Package 1: experiment code

This code implements the revised method in `tex/manuscript_revised_sections.tex` (Sections 3–5).
`smoke_test.py` runs every component on synthetic data. Its outputs are **not** results for the paper.

## Requirements
Python ≥ 3.10:
`pip install numpy scipy pandas networkx scikit-learn pyyaml datasketch torch transformers`.
Tested with torch 2.15 and transformers 5.23.

Hardware:
- **Classical models, CNN-LSTM, simulations:** CPU is sufficient. The CNN-LSTM is faster on a GPU.
- **BERT:** a GPU is strongly recommended. If you have none, use `train_bert_colab.ipynb` on Google Colab (one seed per session, outputs saved to Google Drive).

Run seed 0 first and read `train_seconds` in `timings.csv` before planning the other seeds.

## Run order
```bash
# 0. sanity checks on synthetic data (a few minutes; NOT results)
python smoke_test.py               # diffusion + containment pipeline
python smoke_test_detectors.py     # detection pipeline end to end (uses a tiny random BERT offline)

# 1. detection data integrity (P1)
python data_integrity.py --csv WELFake_Dataset.csv --outdir data/
#    -> data/welfake_clean.csv, data/splits.csv, data/integrity_report.json

# 2. train all detectors on the shared splits (P1)
python train_detectors.py classical --data data/ --out results/train/          # LR, MNB, DT, RF
python train_detectors.py cnnlstm   --data data/ --out results/train/
python train_detectors.py bert      --data data/ --out results/train/          # GPU, or the Colab notebook
python train_detectors.py ensemble  --out results/train/ --members LR RF CNN-LSTM
python train_detectors.py merge     --out results/train/
#    -> results/train/predictions.csv, hparams/*.json, timings.csv
#    (all sub-commands accept --seeds 0 1 2 3 4; default is all five)

# 3. detection metrics + calibration (P1)
python detection_eval.py --pred results/train/predictions.csv --out results/detection/

# 4. response curves (P2-P4); edit config.yaml first (network paths, AUTHOR flags)
python hisb_sim.py --config config.yaml --out results/response_curves.csv \
                   --traj results/trajectories.csv --workers 16

# 5. containment analysis (P3, P5)
python containment_eval.py --resp results/response_curves.csv \
       --scores results/detection/scores_calibrated.csv --out results/containment/ --k_paper <k>
```
Network files (SNAP / MUSAE): `email-Eu-core.txt` (directed), `facebook_combined.txt`,
`musae_facebook_edges.csv` (Page–Page). Self-loops and duplicate arcs are removed, and nodes are relabelled.

## CSV schemas

**predictions.csv** (written by `train_detectors.py merge`; input to detection_eval.py)
| column | type | meaning |
|---|---|---|
| model | str | LR, MNB, DT, RF, CNN-LSTM, BERT, SoftVote, MajorityVote |
| seed | int | split seed (matches splits.csv) |
| item_id | int | id from welfake_clean.csv |
| split | str | `val` or `test` |
| y | int | 1 = misinformation |
| p_fake | float | raw model probability of the fake class |
| logit | float | log-odds of the fake class (CNN-LSTM, BERT); empty for the others |

**timings.csv**: `model, seed, device, train_seconds, infer_seconds_per_1k, peak_rss_mb, peak_gpu_mb`.
This is the source of the runtime table. `peak_rss_mb` is the peak memory of the whole process.

**hparams/<model>_seed<k>.json**: selected hyperparameters, the validation-F1 grid or per-epoch history,
and, for BERT, the share of training articles truncated at 512 word pieces.

**scores_calibrated.csv** (output of detection_eval.py, input to containment_eval.py):
`model, seed, item_id, y, s, s_raw`. Here `s` is the calibrated P(fake) on the test split.

**response_curves.csv** (output of hisb_sim.py): `network, T_det, K, policy, run, a,
support_final, informed_final, T_f, budget, M_size`. There is one row per run and intervention level.
Under common random numbers, the rows with a = 1 are identical across policies and budgets.

**trajectories.csv**: `network, T_det, K, policy, run, a, t, support_frac`, stored for the first `traj_runs` runs.

**containment/metrics.csv**: `dM`, `C` (= Δ_L), with 95 % bootstrap CIs (`*_lo`, `*_hi`),
`MR_mean`, `LR_mean`, `NP_mean`, `mean_a_fake`, `mean_a_real` per (network, T_det, K, policy, model, seed, rule).

**containment/paired_tests.csv**: Wilcoxon signed-rank tests on per-run misinformation reach (MR) and
legitimate reach (LR), with matched-pairs rank-biserial effect size and Holm-adjusted p (`*_p_holm`).

**containment/frontier.csv**, **efficiency_gap.csv**: hard and soft frontier points, and the gap of every
soft rule to the hard concave envelope at equal collateral (Proposition 2 predicts a gap ≥ 0).

**containment/shift_robustness.csv**, **stability_tradeoff.csv**: outcomes under the score shift
s' = σ(logit(s)+δ), with W1 distances. For each k: efficiency at δ = 0 and the largest |ΔC| per unit of W1.

## What has been tested here, and what has not
- `smoke_test_detectors.py` runs every detector step on a synthetic corpus: data integrity, the four classical models,
  the CNN-LSTM, the BERT training loop (with a tiny randomly initialised BERT, offline), ensembles, merge, and evaluation.
  The BERT loop was additionally checked to learn a separable synthetic task.
- **Not tested here:** downloading the real `bert-base-uncased` (the Hugging Face Hub was not reachable)
  and GPU mixed precision. Both use standard `transformers` / `torch.autocast` APIs. The first Colab run of seed 0 is the real test.

## Choices you must confirm (config.yaml, flags marked `AUTHOR`)
n_seeds, seed_state, init_rule, refute, T_max, eps, adeg_fill.
MJBN targets the K·N nodes with the highest subjective judgement α_v (re-drawn every run).
Seeding every node in Support together with `init_rule: message` makes the HISB opinion chain inert
(Remark 1). `smoke_test.py` checks this.
