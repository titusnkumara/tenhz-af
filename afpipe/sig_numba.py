"""Numba port of sig.extract_features_window / sig.window_features (same 21 features, same MATLAB quirks).
Parity target: identical float32 features (afpipe stores X as float32). Use window_features_fast() as a drop-in."""
import numpy as np
from numba import njit

_EPS = float(np.finfo(np.float64).eps)
E_RR = np.arange(0.0, 3000.0 + 25.0, 25.0); E_DRR = np.arange(-2000.0, 2000.0 + 25.0, 25.0)
E_RR50 = np.arange(0.0, 3000.0 + 50.0, 50.0); E_DRR50 = np.arange(-2000.0, 2000.0 + 50.0, 50.0)


@njit(cache=True)
def _hazen(xs, p):                       # numpy percentile(method="hazen") on a sorted array
    n = len(xs); v = n * p / 100.0 + 0.5 - 1.0
    if v <= 0: return xs[0]
    if v >= n - 1: return xs[n - 1]
    i = int(np.floor(v)); g = v - i
    return xs[i] + g * (xs[i + 1] - xs[i])


@njit(cache=True)
def _corr(a, b):
    if len(a) < 2 or len(b) < 2 or len(a) != len(b): return 0.0
    da = a - np.mean(a); db = b - np.mean(b); den = np.sqrt(np.dot(da, da) * np.dot(db, db))
    if den <= 0.0 or not np.isfinite(den): return 0.0
    r = np.dot(da, db) / den
    return r if np.isfinite(r) else 0.0


@njit(cache=True)
def _std1(x):
    n = len(x)
    if n < 2: return 0.0
    m = np.mean(x); s = 0.0
    for v in x: s += (v - m) ** 2
    return np.sqrt(s / (n - 1))


@njit(cache=True)
def _hist_nonzero(x, y, ex, ey):
    nx = len(ex) - 1; ny = len(ey) - 1; H = np.zeros((nx, ny), np.bool_); c = 0
    for k in range(len(x)):
        i = np.searchsorted(ex, x[k], side="right"); j = np.searchsorted(ey, y[k], side="right")
        if x[k] == ex[-1]: i -= 1
        if y[k] == ey[-1]: j -= 1
        if i < 1 or i > nx or j < 1 or j > ny: continue
        if not H[i - 1, j - 1]:
            H[i - 1, j - 1] = True; c += 1
    return float(c)


@njit(cache=True)
def _nearest(q, ref):                    # argmin |q - ref| per q (first index on ties); ref sorted, distinct
    out = np.zeros(len(q), np.int64); m = len(ref)
    if m == 0: return out
    for k in range(len(q)):
        j = np.searchsorted(ref, q[k], side="left")
        if j <= 0: out[k] = 0
        elif j >= m: out[k] = m - 1
        else: out[k] = j - 1 if abs(q[k] - ref[j - 1]) <= abs(ref[j] - q[k]) else j
    return out


@njit(cache=True)
def _interp1_nearest(x, xq):
    out = np.zeros(len(xq), np.int64)
    if len(x) == 1: return out
    for k in range(len(xq)):
        j = np.searchsorted(x, xq[k], side="right") - 1
        j = min(max(j, 0), len(x) - 2)
        out[k] = j + 1 if (xq[k] - x[j]) >= (x[j + 1] - xq[k]) else j
    return out


@njit(cache=True)
def features(rr, spl, spa, dl, noise_thresh, E1, E2, E3, E4):
    f = np.zeros(21); n = len(rr)
    if n == 0: return f
    med = np.median(rr); lo_b = 0.6 * med; hi_b = 1.6 * med
    ect = (rr < lo_b) | (rr > hi_b); nect = ect.sum(); ectopic_percent = nect / n * 100.0
    ngood = n - nect
    if nect > 0 and ngood > 1:
        gi = np.empty(ngood); gr = np.empty(ngood); c = 0
        for k in range(n):
            if not ect[k]: gi[c] = k + 1.0; gr[c] = rr[k]; c += 1
        xq = np.arange(1, n + 1).astype(np.float64); rc = np.interp(xq, gi, gr)
        sl_ = (gr[1] - gr[0]) / (gi[1] - gi[0]); sr_ = (gr[-1] - gr[-2]) / (gi[-1] - gi[-2])
        for k in range(n):
            if xq[k] < gi[0]: rc[k] = gr[0] + sl_ * (xq[k] - gi[0])
            elif xq[k] > gi[-1]: rc[k] = gr[-1] + sr_ * (xq[k] - gi[-1])
            if rc[k] < 1.0: rc[k] = 1.0
    else:
        rc = rr.copy()
    M = len(spl); D = len(dl)
    if M > 0 and D > 0:
        qa = spa[_interp1_nearest(spl, dl)]
    else:
        qa = np.zeros(0)
    mean_q = np.mean(qa) if len(qa) else 0.0
    std_q = _std1(qa) if len(qa) > 1 else 0.0
    ref_amp = abs(mean_q)
    if ref_amp < _EPS: ref_amp = 1.0
    drr = rr[1:] - rr[:-1]
    std_rr = _std1(rr) if n > 1 else 0.0
    pnn = 0.0
    if n > 1:
        cnt = 0
        for v in drr:
            if abs(v) > 50.0: cnt += 1
        pnn = cnt / max(n - 1, 1) * 100.0
    rs = np.sort(rr); iqr = _hazen(rs, 75.0) - _hazen(rs, 25.0)
    near = np.zeros(M, np.bool_)
    if M > 0 and D > 0:
        for k in range(M):
            best = 1e300
            for d in dl:
                v = abs(spl[k] - d)
                if v < best: best = v
            near[k] = best <= 2.0
    nb = M - near.sum(); base = np.empty(nb); c = 0
    for k in range(M):
        if not near[k]: base[c] = spa[k]; c += 1
    if nb == 0: bmean = 0.0; brange = 0.0
    else: bmean = np.mean(base); brange = base.max() - base.min()
    nec = _hist_nonzero(rr[1:], drr, E1, E2) if len(drr) > 0 else 0.0
    if n >= 32:
        s0 = (n - 32) // 2; rm = rr[s0:s0 + 32]
        nec_mid = _hist_nonzero(rm[1:], rm[1:] - rm[:-1], E3, E4) if len(rm) >= 2 else 0.0
    else:
        nec_mid = nec
    rel_std = std_rr / (med + _EPS); rel_iqr = iqr / (med + _EPS); rel_std_q = std_q / (ref_amp + _EPS)
    rel_bm = bmean / (ref_amp + _EPS); rel_br = brange / (ref_amp + _EPS)
    if D == 0 or abs(mean_q) < _EPS or M == 0: ghd = 0.0
    else:
        t8 = 0.5 * abs(mean_q); cnt = 0
        for v in spa:
            if abs(v) > t8: cnt += 1
        ghd = cnt / D
    if n >= 10:
        x = np.arange(1, n + 1).astype(np.float64); xm = np.mean(x); ym = np.mean(rc); sxy = 0.0; sxx = 0.0
        for k in range(n): sxy += (x[k] - xm) * (rc[k] - ym); sxx += (x[k] - xm) ** 2
        rr_slope = (sxy / sxx) / (med + _EPS)
        c1 = _corr(rr[:-1], rr[1:]) if n > 2 else 0.0
        c2 = _corr(rr[:-2], rr[2:]) if n > 3 else 0.0
    else:
        rr_slope = 0.0; c1 = 0.0; c2 = 0.0
    kn = _nearest(spl, dl) if (M > 0 and D > 0) else np.zeros(0, np.int64)   # nearest detection per sparse sample (13, 17, 18)
    if D == 0 or abs(mean_q) < _EPS or M == 0: nqhd = 0.0
    else:
        ex = np.zeros(M, np.bool_)
        for d in kn:
            for p in range(max(0, d - 1), min(M, d + 2)): ex[p] = True
        t13 = 0.3 * abs(mean_q); cnt = 0; nn = 0
        for k in range(M):
            if not ex[k]:
                nn += 1
                if abs(spa[k]) > t13: cnt += 1
        nqhd = 0.0 if nn == 0 else cnt / D
    sd = spl[1:] - spl[:-1] if M > 1 else np.zeros(0)
    if len(sd) >= 2:
        msd = np.mean(sd); sir = (sd.max() - sd.min()) / (msd + _EPS)
        c1s = _corr(sd[:-1], sd[1:]) if len(sd) > 3 else 0.0
    else:
        sir = 0.0; c1s = 0.0
    if D > 2 and M > 0:
        di = _nearest(dl, spl); cs = np.zeros(M + 1)
        for k in range(M): cs[k + 1] = cs[k] + abs(spa[k])
        tot = 0.0; nok = 0
        for d in di:
            ls = max(0, d - 3); le = d - 1; re = min(M - 1, d + 3)
            lsum = cs[le + 1] - cs[ls]; qs = cs[re + 1] - cs[ls]
            if qs > 1e-6: tot += lsum / qs; nok += 1
        pw = tot / nok if nok > 0 else 0.5
        pw = min(max(pw, 0.01), 10.0)
    else:
        pw = 0.5
    if D > 0 and M > 0:
        ex = np.zeros(M, np.bool_)
        for d in kn:
            for p in range(max(0, d - 1), min(M, d + 2)): ex[p] = True
        prev = 0.0; have = False; zc = 0.0; nn = 0
        for k in range(M):
            if not ex[k]:
                sgn = np.sign(spa[k]); nn += 1
                if have: zc += abs(sgn - prev)
                prev = sgn; have = True
        zcd = zc / 2.0 / (D + _EPS) if nn >= 2 else 0.0
        zcd = min(zcd, 20.0)
    else:
        zcd = 0.0
    if D >= 5 and M > 0:
        idx = np.minimum(kn, len(spa) - 1); seq = spa[idx]
        ac = min(max(_corr(seq[:-1], seq[1:]), -1.0), 1.0) if len(seq) >= 3 else 0.0
    else:
        ac = 0.0
    if nb > 0:
        c5 = 0.0; c15 = 0.0; cn = 0.0
        for v in base:
            if abs(v) > 0.05: c5 += 1
            if abs(v) > 0.15: c15 += 1
            if abs(v) > noise_thresh: cn += 1
        bar = c5 / c15 if c15 > 0 else c5
        bar = min(max(bar, 1.0), 1e6); snf = cn / n
    else:
        bar = 1.0; snf = 0.0
    vals = (nec, rel_std, pnn, rel_iqr, rel_std_q, rel_bm, rel_br, ghd, ectopic_percent, rr_slope, c1, c2,
            nqhd, sir, c1s, pw, zcd, ac, nec_mid, bar, snf)
    for k in range(21):
        v = vals[k]; f[k] = v if np.isfinite(v) else 0.0
    return f


@njit(cache=True)
def _window_features(beats, si, sv, fs, nbeat, noise_mv, E1, E2, E3, E4):
    nw = (len(beats) - 1) // nbeat if len(beats) >= nbeat + 1 else 0
    X = np.zeros((nw, 21)); bf = beats.astype(np.float64); rr_all = (bf[1:] - bf[:-1]) / fs * 1000.0
    for k in range(nw):
        s = k * nbeat; lo = np.searchsorted(si, beats[s], side="left"); hi = np.searchsorted(si, beats[s + nbeat], side="left")
        X[k] = features(rr_all[s:s + nbeat], si[lo:hi].astype(np.float64), sv[lo:hi].astype(np.float64),
                        bf[s:s + nbeat + 1], noise_mv, E1, E2, E3, E4)
    return X


def window_features_fast(beats, si, sv, fs, nbeat, noise_mv):
    return _window_features(np.asarray(beats, np.int64), np.asarray(si, np.int64), np.asarray(sv, np.float64), float(fs),
                            int(nbeat), float(noise_mv), E_RR, E_DRR, E_RR50, E_DRR50)
