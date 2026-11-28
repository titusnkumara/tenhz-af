"""Stand-ins for external detectors, used to test the adapter (not real detectors)."""
import numpy as np
from scipy.signal import find_peaks

def sparse_detect(idx, val, fs, gate=0.05):                  # input: sparse
    a = np.abs(val); pk, _ = find_peaks(a, height=max(gate, 0.35 * np.percentile(a, 99)) if len(a) > 5 else 9)
    b = idx[pk]; return b[np.r_[True, np.diff(b) > round(0.25 * fs)]] if len(b) else b

def native_detect(x, fs):                                      # input: native (does its own filtering)
    d = np.abs(np.diff(x, prepend=x[0])); pk, _ = find_peaks(d, height=0.5 * np.percentile(d, 99.5) if len(x) > 50 else 9, distance=int(0.25 * fs))
    return pk.astype(np.int64)
