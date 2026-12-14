#!/usr/bin/env python3
"""Replace the Email rows of the original response_curves.csv / trajectories.csv with the re-run.
USAGE: python merge_email_rerun.py results/response_curves.csv results/response_curves_email_v2.csv results/response_curves_v2.csv
"""
import sys
import pandas as pd

old, new, out = sys.argv[1:4]
A = pd.read_csv(old)
B = pd.read_csv(new)
assert set(B.network) == {"Email"}, "the re-run file must contain only Email"
C = pd.concat([A[A.network != "Email"], B], ignore_index=True)
C.to_csv(out, index=False)
print(f"kept {len(A) - (A.network == 'Email').sum()} non-Email rows, added {len(B)} Email rows -> {out}")
