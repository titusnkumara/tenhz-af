"""parity_features.py - compares the Python window features with MATLAB's, on the SAME beats and sparse samples.

    python tools/parity_features.py --cache <MATLAB cache dir> --db mitdb [--record 0]

Reads <cache>/qrs_<db>.mat (det_locs_all, sparse_locs_all, sparse_amps_all) and <cache>/features_<db>_unfiltered.mat, feeds
MATLAB's beats and sparse samples to afpipe.sig.window_features and prints, per feature column, the correlation and the median
relative difference. Columns that disagree show which definitions to port exactly from extract_features_window.m.
Needs MATLAB v7 (not v7.3) files; save a small database that way, or re-save with `save(..., '-v7')`.
"""
import argparse, os, sys
import numpy as np
from scipy.io import loadmat
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afpipe import sig

ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--db", required=True)
ap.add_argument("--record", type=int, default=0); ap.add_argument("--fs", type=float, default=360); a = ap.parse_args()
Q = loadmat(os.path.join(a.cache, f"qrs_{a.db}.mat")); F = loadmat(os.path.join(a.cache, f"features_{a.db}_unfiltered.mat"))
i = a.record; beats = Q["det_locs_all"].ravel()[i].ravel().astype(np.int64) - 1
si = Q["sparse_locs_all"].ravel()[i].ravel().astype(np.int64) - 1; sv = Q["sparse_amps_all"].ravel()[i].ravel().astype(float)
M = F["features_full"][F["record_ids"].ravel() == i + 1]
X = sig.window_features(beats, si, sv, a.fs, 64, 1.0)
n = min(len(X), len(M)); print(f"record {i}: {len(X)} python windows, {len(M)} MATLAB windows, comparing {n}")
for k, name in enumerate(sig.FEATS[:min(21, M.shape[1])]):
    r = np.corrcoef(X[:n, k], M[:n, k])[0, 1] if X[:n, k].std() > 0 and M[:n, k].std() > 0 else float("nan")
    rel = np.median(np.abs(X[:n, k] - M[:n, k]) / (np.abs(M[:n, k]) + 1e-9))
    print(f"  {k + 1:2d} {name:12s} r = {r:6.3f}   median relative difference {rel:8.3f}")
