"""parity_senior.py - checks the Python senior stage (KDE valley shift, HMM, lead-off override) against MATLAB output.

    python tools/parity_senior.py results/our_windows.csv [--db afdb ltaf ...]

our_windows.csv (from pipeline/p05b_export_our_windows.m) holds, per window, MATLAB's raw ensemble probability and its final
prediction. The probabilities go through afpipe.model.senior_record with the paper's settings and the predictions are compared.
The noise override cannot be applied (the CSV has no feature 21), so a few windows can differ; expect > 99.9% agreement.
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afpipe.data import DEFAULTS
from afpipe.model import senior_record

ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--db", nargs="*"); a = ap.parse_args()
T = pd.read_csv(a.csv, dtype={"unit": str, "recording": str}); S = DEFAULTS["senior"]
for db, g in T.groupby("db"):
    if a.db and db not in a.db:
        continue
    same = n = 0; tp = fp = fn = 0
    for _, r in g.sort_values(["recording", "t_start"]).groupby("recording", sort=False):
        pred = senior_record(r.prob.values, (r.t_end - r.t_start).values, np.zeros(len(r)), S)
        m = r.pred.values > 0; same += int((pred == m).sum()); n += len(r)
        y = r.label.values > 0; tp += int((pred & y).sum()); fp += int((pred & ~y).sum()); fn += int((~pred & y).sum())
    print(f"{db:9s} agreement with MATLAB {100 * same / n:7.3f}%   python F1 {200 * tp / max(2 * tp + fp + fn, 1):6.2f}   ({n} windows)")
