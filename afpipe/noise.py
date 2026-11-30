"""10 Hz noise estimate for each 64-beat window (the 'guard'), used by the senior stage to temper noisy windows.

Three measures of the min-max points that lie away from the detected beats (more than 0.12 s from every beat of the
window), each relative to the window's QRS amplitude q (median over beats of the largest |value| within 0.12 s):
  lp90  log10(90th percentile of |value| / q + 1e-4)
  lp99  log10(99th percentile of |value| / q + 1e-4)
  f03   fraction of those points with |value| > 0.3 q
A degree-2 ridge regression maps them to an SNR estimate in dB (clean signal = 30). Coefficients are per detector,
because the beats enter the measures; tools/train_guard.py fits them on MITDB (without 118, 119) with added NSTDB noise
(bw, em, ma; em only outside the stretches used in 118e*/119e*) and writes configs/guard_<detector>.csv.
Windows where the measures are undefined (fewer than 8 min-max points, 2 beats or 6 off-beat points) get 30 dB.
"""
import os
import numpy as np

try:
    from numba import njit
except ImportError:                                            # pragma: no cover
    njit = lambda *a, **k: (a[0] if a and callable(a[0]) else (lambda f: f))

CLEAN_DB = 30.0
NFEAT = 3


@njit(cache=True)
def _pct(x, q):
    """numpy.percentile, linear interpolation, on a copy."""
    s = np.sort(x); n = len(s); r = q / 100.0 * (n - 1); lo = int(np.floor(r)); hi = min(lo + 1, n - 1)
    return s[lo] + (s[hi] - s[lo]) * (r - lo)


@njit(cache=True)
def window_measures(beats, si, sv, fs, nbeat):
    """(n_windows, 3) lp90, lp99, f03; NaN where undefined. Window w spans [beats[w*nbeat], beats[(w+1)*nbeat])."""
    nw = (len(beats) - 1) // nbeat if len(beats) >= nbeat + 1 else 0
    out = np.full((nw, NFEAT), np.nan)
    rad = 0.12 * fs
    for w in range(nw):
        lo_s = beats[w * nbeat]; hi_s = beats[(w + 1) * nbeat]
        a = np.searchsorted(si, lo_s); b = np.searchsorted(si, hi_s)
        ba = np.searchsorted(beats, lo_s); bb_ = np.searchsorted(beats, hi_s)
        bb = beats[ba:bb_]
        if b - a < 8 or len(bb) < 2:
            continue
        s_i = si[a:b]; s_v = sv[a:b]; n = len(s_i)
        near = np.zeros(n, np.bool_)
        for k in range(n):
            j = np.searchsorted(bb, s_i[k])
            d = 1e18
            if j < len(bb):
                d = min(d, abs(s_i[k] - bb[j]))
            if j > 0:
                d = min(d, abs(s_i[k] - bb[j - 1]))
            near[k] = d <= rad
        amps = np.empty(len(bb)); na = 0
        for t in bb:
            i0 = np.searchsorted(s_i, t - rad); i1 = np.searchsorted(s_i, t + rad)
            if i1 > i0:
                m = 0.0
                for k in range(i0, i1):
                    m = max(m, abs(s_v[k]))
                amps[na] = m; na += 1
        if na < 2:
            continue
        q = np.median(amps[:na]) + 1e-9
        no = n - near.sum()
        if no < 6:
            continue
        o = np.empty(no); c = 0
        for k in range(n):
            if not near[k]:
                o[c] = abs(s_v[k]); c += 1
        out[w, 0] = np.log10(_pct(o, 90.0) / q + 1e-4)
        out[w, 1] = np.log10(_pct(o, 99.0) / q + 1e-4)
        out[w, 2] = np.mean(o > 0.3 * q)
    return out


def _poly2(z):
    """sklearn PolynomialFeatures(2, include_bias=False) column order for 3 inputs."""
    a, b, c = z[:, 0], z[:, 1], z[:, 2]
    return np.c_[a, b, c, a * a, a * b, a * c, b * b, b * c, c * c]


def guard_path(cfg, detector=None):
    d = detector or cfg["detector"]
    p = cfg["windows"].get("guard_file") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", f"guard_{d}.csv")
    return os.path.normpath(p)


def load_guard(path):
    """CSV with columns name,value: mean1_0..2, scale1_0..2, mean2_0..8, scale2_0..8, coef_0..8, intercept."""
    if not os.path.exists(path):
        return None
    v = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and not line.startswith("name,"):
                k, x = line.split(",")[:2]; v[k] = float(x)
    g = lambda p, n: np.array([v[f"{p}_{i}"] for i in range(n)])
    return dict(mean1=g("mean1", 3), scale1=g("scale1", 3), mean2=g("mean2", 9), scale2=g("scale2", 9), coef=g("coef", 9), intercept=v["intercept"])


def save_guard(path, G, note=""):
    with open(path, "w") as f:
        f.write(f"# 10 Hz noise estimate (afpipe/noise.py); {note}\nname,value\n")
        for p, n in (("mean1", 3), ("scale1", 3), ("mean2", 9), ("scale2", 9), ("coef", 9)):
            for i in range(n):
                f.write(f"{p}_{i},{float(G[p][i])!r}\n")
        f.write(f"intercept,{float(G['intercept'])!r}\n")


def estimate(M, G):
    """SNR estimate (dB) from window_measures output; 30 dB where undefined or when no coefficients are given."""
    out = np.full(len(M), CLEAN_DB)
    if G is None or len(M) == 0:
        return out
    ok = np.isfinite(M).all(1)
    if ok.any():
        z = (M[ok] - G["mean1"]) / G["scale1"]; z = (_poly2(z) - G["mean2"]) / G["scale2"]
        out[ok] = z @ G["coef"] + G["intercept"]
    return out
