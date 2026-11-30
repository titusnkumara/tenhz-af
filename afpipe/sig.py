"""10 Hz min-max representation, detector adapters, windows, labels and the 20 + 1 window features.

The pipeline follows the paper's Methods: band-pass (2nd-order Butterworth, zero phase), blocks of floor(2*fs/10)
samples, the minimum and maximum of each block kept at their original sample positions, QRS detection on that
sparse sequence, windows of 64 detected beats, 20 features (9 rhythm, 11 morphology/amplitude) + 1 quality measure.

FEATURE DEFINITIONS: extract_features_window is a line-by-line port of extract_features_window.m, including MATLAB's
iqr (prctile midpoint percentiles), interp1 'nearest' tie rule (half rounds up) and the index semantics of
min(abs(sparse_locs - det_locs'), [], 2) in features 13, 17 and 18. Remaining difference: NaN/Inf are set to 0 at the end
(MATLAB returns them). window_features (how windows are cut) is not from the MATLAB caller. Confirm with
tools/parity_features.py against MATLAB output.
"""
import importlib, os
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

FEATS = [
    "nec", "rel_std", "pnn50", "rel_iqr", "rel_std_qrs", "rel_baseline_mean", "rel_baseline_range",
    "global_high_density", "ectopic_feat", "rr_slope", "corr_lag1", "corr_lag2", "non_qrs_high_density",
    "sparse_int_range", "corr_lag1_sparse", "pwave_ratio", "zc_density", "autocorr_", "nec_mid",
    "baseline_amp_ratio", "severe_noise_frac",
]
RHYTHM = [0, 1, 2, 3, 8, 9, 10, 11, 18]                  # 0-based indices for MATLAB [1 2 3 4 9 10 11 12 19]
MORPH = [4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 19]         # 0-based indices for MATLAB [5 6 7 8 13 14 15 16 17 18 20]
NOISE_COL, NCLF = 20, 20
GUARD_COL = 21                                           # 10 Hz noise estimate in dB (afpipe/noise.py), senior stage only
VERSION = "feat-matlab-5"   # + bundled tenhz-qrs 2.1.1 (TiTen/Fusion recover on by default; invalidates old caches)


# ----------------------------------------------------------------------------------------------- detectors
def _check(b, n):
    b = np.unique(np.asarray(b).astype(np.int64).ravel())
    if len(b) and (b[0] < 0 or b[-1] >= n):
        raise ValueError("detector returned sample indices outside the segment (expected 0-based indices into the input)")
    return b


def build_detector(dcfg):
    kind = dcfg.get("kind", "builtin")
    if kind == "builtin":
        gate, rel = dcfg.get("amp_gate", 0.05), dcfg.get("rel", 0.35)

        def det(idx, val, seg, fs):                       # TEST/FALLBACK detector, not the paper's MinEl
            a = np.abs(val)
            if len(a) < 5:
                return np.zeros(0, np.int64)
            pk, _ = find_peaks(a, height=max(gate, rel * np.percentile(a, 99)))
            b = idx[pk]
            return b[np.r_[True, np.diff(b) > round(0.25 * fs)]] if len(b) else b
        return det, None
    if kind == "external":
        fn = getattr(importlib.import_module(dcfg["module"]), dcfg["function"]); args = dcfg.get("args") or {}
        if dcfg.get("input", "sparse") == "sparse":       # fn(idx int64, val float64, fs, **args) -> QRS sample indices
            def det(idx, val, seg, fs):
                return _check(fn(np.ascontiguousarray(idx, dtype=np.int64), np.ascontiguousarray(val, dtype=np.float64), float(fs), **args), len(seg))
            def warm():
                t = np.arange(7500) / 250.0
                x = np.sin(2 * np.pi * 1.2 * t) ** 41 + 0.02 * np.random.default_rng(0).standard_normal(len(t))
                idx = np.arange(0, 7500, 25, dtype=np.int64)
                return fn(idx, x[idx], 250.0, **args)
        else:                                             # fn(x float64, fs, **args) -> QRS sample indices
            def det(idx, val, seg, fs):
                return _check(fn(np.ascontiguousarray(seg, dtype=np.float64), float(fs), **args), len(seg))
            def warm():
                t = np.arange(7500) / 250.0
                x = np.sin(2 * np.pi * 1.2 * t) ** 41 + 0.02 * np.random.default_rng(0).standard_normal(len(t))
                return fn(x, 250.0, **args)
        return det, (warm if dcfg.get("warmup", True) else None)
    raise ValueError(f"unknown detector kind {kind!r}")


# ----------------------------------------------------------------------------------------------- sparse + detect
def _mround(x):
    """MATLAB round: halves away from zero (Python's round sends 32.5 to 32, MATLAB to 33)."""
    return int(np.floor(abs(x) + 0.5) * np.sign(x))


def _matlab_filtfilt(b, a, x):
    """MATLAB filtfilt: odd reflection of 3*(nfilt-1) samples with steady-state initial conditions."""
    return filtfilt(b, a, x, padtype="odd", padlen=3 * (max(len(a), len(b)) - 1))


def _bandpass_like_detect_qrs(c, b, a, pad_len):
    """detect_qrs.m: mirror-pad pad_len samples at both ends (flip, edge sample included), filtfilt, crop."""
    if len(c) < pad_len:
        pad_len = len(c) // 2
    if pad_len > 0:
        front = c[:min(pad_len, len(c))][::-1]; back = c[len(c) - min(pad_len, len(c)):][::-1]
        y = _matlab_filtfilt(b, a, np.concatenate([front, c, back]))
        return y[len(front):len(y) - len(back)]
    return _matlab_filtfilt(b, a, c)


def orient_upright(beats, si, sv, fs):
    """Per-record QRS polarity: the sign of the median 10 Hz amplitude at the detected beats (beats from a detector that
    already sits on the dominant QRS extremum, e.g. tenhz-qrs >= 2.1 with snap=True). One searchsorted and one median.
    Returns the 10 Hz amplitudes flipped upright and the polarity (+1 or -1)."""
    if len(beats) == 0 or len(si) == 0:
        return sv, 1
    j = np.clip(np.searchsorted(si, beats), 1, len(si) - 1)
    j = np.where(np.abs(si[j - 1] - beats) <= np.abs(si[j] - beats), j - 1, j)
    pol = -1 if np.median(sv[j]) < 0 else 1
    return (sv * pol if pol < 0 else sv), pol


def detect_record(x, fs, S, det):
    """p01_precache_physionet.m + detect_qrs.m: 45-min chunks (block-aligned, zero-padded to a block multiple),
    2nd-order Butterworth band-pass with mirror padding, per-block min and max at their sample positions (sorted,
    duplicates removed), detection on the 10 Hz sequence, then one refractory pass over the merged detections.
    Returns beats, sparse idx, sparse val (native samples, 0-based)."""
    N = len(x); B = _mround(2 * fs / S["target_hz"])                 # blockSize = round(2*Fs/Fs_det), Fs_det = 10
    clen = (int(S["chunk_min"] * 60 * fs) // B) * B
    b, a = butter(2, [S["band"][0] / (fs / 2), S["band"][1] / (fs / 2)], "bandpass")
    pad = _mround(3 * 2 * fs / 8); I, V, Bt = [], [], []
    for st in range(0, N, clen):
        seg = np.nan_to_num(np.asarray(x[st:st + clen], dtype=np.float64)); n = len(seg)
        if n == 0:
            continue
        c = np.concatenate([seg, np.zeros((-n) % B)])
        y = _bandpass_like_detect_qrs(c, b, a, pad)
        nb = len(y) // B
        if nb == 0:
            continue
        blk = y[:nb * B].reshape(nb, B); ar = np.arange(nb); base = ar * B
        imin, imax = blk.argmin(1), blk.argmax(1)               # first occurrence, as MATLAB min/max
        idx = np.concatenate([base + imin, base + imax]); val = np.concatenate([blk[ar, imin], blk[ar, imax]])
        o = np.argsort(idx, kind="stable"); idx, val = idx[o], val[o]
        u = np.r_[True, np.diff(idx) != 0]; idx, val = idx[u], val[u]   # unique(..., 'stable')
        I.append(idx + st); V.append(val)
        Bt.append(np.asarray(det(idx, val, c, fs), dtype=np.int64) + st)
    if not I:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    bt = np.unique(np.concatenate(Bt)) if Bt else np.zeros(0, np.int64)
    if len(bt):
        bt = bt[np.r_[True, np.diff(bt) > _mround(S["refractory_s"] * fs)]]   # MATLAB round(0.25*Fs): 32.5 -> 33
    si = np.concatenate(I); sv = np.concatenate(V)
    u = np.r_[True, np.diff(si) != 0] if len(si) else np.zeros(0, bool)
    si, sv = si[u], sv[u]
    if S.get("orient_upright"):                                 # optional, off for the paper reproduction
        sv, _ = orient_upright(bt, si, sv, fs)
    return bt, si, sv


# ----------------------------------------------------------------------------------------------- features
_EPS = float(np.finfo(np.float64).eps)


def _corr1d(a, b):
    if len(a) < 2 or len(b) < 2 or len(a) != len(b):
        return 0.0
    da = a - np.mean(a)
    db = b - np.mean(b)
    den = np.sqrt(np.dot(da, da) * np.dot(db, db))
    if den <= 0.0 or not np.isfinite(den):
        return 0.0
    r = float(np.dot(da, db) / den)
    return r if np.isfinite(r) else 0.0


def _hist2d_nonzero(x, y, x_edges, y_edges):
    if len(x) == 0 or len(y) == 0:
        return 0.0
    H, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    return float(np.count_nonzero(H > 0))


def _nearest_sparse_idx(query_locs, sparse_locs):
    """0-based index in sparse_locs closest to each element of query_locs (matches MATLAB min(abs(a - b'), [], 2))."""
    sl = np.asarray(sparse_locs, dtype=np.float64)
    ql = np.asarray(query_locs, dtype=np.float64)
    if len(sl) == 0 or len(ql) == 0:
        return np.zeros(len(ql), dtype=np.int64)
    idx = np.abs(ql[:, None] - sl[None, :]).argmin(axis=1)
    return idx.astype(np.int64)


def _interp1_nearest_idx(x, xq):
    """0-based index chosen by MATLAB interp1(x, y, xq, 'nearest', 'extrap') for sorted, distinct x.
    Exact midpoints go to the larger sample point (MATLAB rounds half up); outside the range the end point is used."""
    x = np.asarray(x, dtype=np.float64)
    xq = np.asarray(xq, dtype=np.float64)
    if len(x) == 1:
        return np.zeros(len(xq), dtype=np.int64)
    j = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)   # left neighbour
    take_right = (xq - x[j]) >= (x[j + 1] - xq)
    return np.clip(np.where(take_right, j + 1, j), 0, len(x) - 1).astype(np.int64)


def _matlab_iqr(x):
    """MATLAB iqr = prctile(x,75) - prctile(x,25): midpoint percentiles (i-0.5)/n, clamped at the ends (numpy 'hazen')."""
    q75, q25 = np.percentile(x, [75, 25], method="hazen")
    return float(q75 - q25)


def extract_features_window(rr_ms, sparse_locs, sparse_amps, det_locs, fs=250.0, amp_thresh=0.0,
                            active_idx=None, noise_thresh=0.5):
    """Port of MATLAB extract_features_window returning a 21-element float64 row vector."""
    if active_idx is None:
        active_set = set(range(1, 22))
    else:
        active_set = set(int(i) for i in np.asarray(active_idx).ravel())
    if noise_thresh is None:
        noise_thresh = 0.5
    noise_thresh = float(noise_thresh)

    rr = np.asarray(rr_ms, dtype=np.float64).ravel()
    sp_locs = np.asarray(sparse_locs, dtype=np.float64).ravel()
    sp_amps = np.asarray(sparse_amps, dtype=np.float64).ravel()
    d_locs = np.asarray(det_locs, dtype=np.float64).ravel()

    n = len(rr)
    if n == 0:
        return np.zeros(21, dtype=np.float64)

    median_rr = float(np.median(rr))
    lower_bound = 0.6 * median_rr
    upper_bound = 1.6 * median_rr
    is_ectopic = (rr < lower_bound) | (rr > upper_bound)
    ectopic_percent = float(np.sum(is_ectopic) / n * 100.0)

    good_mask = ~is_ectopic
    if np.sum(is_ectopic) > 0 and np.sum(good_mask) > 1:
        good_idx = np.flatnonzero(good_mask).astype(np.float64) + 1.0
        good_rr = rr[good_mask]
        x_q = np.arange(1, n + 1, dtype=np.float64)
        rr_clean = np.interp(x_q, good_idx, good_rr)
        # Linear extrapolation at boundaries to match MATLAB interp1(..., 'linear', 'extrap')
        left_mask = x_q < good_idx[0]
        if np.any(left_mask) and len(good_idx) >= 2:
            slope_l = (good_rr[1] - good_rr[0]) / (good_idx[1] - good_idx[0])
            rr_clean[left_mask] = good_rr[0] + slope_l * (x_q[left_mask] - good_idx[0])
        right_mask = x_q > good_idx[-1]
        if np.any(right_mask) and len(good_idx) >= 2:
            slope_r = (good_rr[-1] - good_rr[-2]) / (good_idx[-1] - good_idx[-2])
            rr_clean[right_mask] = good_rr[-1] + slope_r * (x_q[right_mask] - good_idx[-1])
        rr_clean = np.maximum(rr_clean, 1.0)
    else:
        rr_clean = rr.copy()

    ref_rr = median_rr

    if len(sp_locs) > 0 and len(d_locs) > 0:
        q_idx = _interp1_nearest_idx(sp_locs, d_locs)
        qrs_amps = sp_amps[q_idx]
    else:
        qrs_amps = np.zeros(0, dtype=np.float64)

    mean_qrs_amp = float(np.mean(qrs_amps)) if len(qrs_amps) else 0.0
    std_qrs_amp = float(np.std(qrs_amps, ddof=1)) if len(qrs_amps) > 1 else 0.0
    ref_amp = abs(mean_qrs_amp)
    if ref_amp < _EPS:
        ref_amp = 1.0

    diff_rr = np.diff(rr)
    std_rr = float(np.std(rr, ddof=1)) if n > 1 else 0.0
    pnn50 = float(np.sum(np.abs(diff_rr) > 50.0) / max(n - 1, 1) * 100.0) if n > 1 else 0.0
    if n > 0:
        iqr_rr = _matlab_iqr(rr)
    else:
        iqr_rr = 0.0

    margin = 2.0
    if len(sp_locs) > 0 and len(d_locs) > 0:
        dist_to_det = np.min(np.abs(sp_locs[:, None] - d_locs[None, :]), axis=1)
        qrs_near = dist_to_det <= margin
    else:
        qrs_near = np.zeros(len(sp_locs), dtype=bool)

    baseline_amps = sp_amps[~qrs_near] if len(sp_amps) else np.zeros(0, dtype=np.float64)
    if len(baseline_amps) == 0:
        baseline_mean = 0.0
        baseline_range = 0.0
    else:
        baseline_mean = float(np.mean(baseline_amps))
        baseline_range = float(np.max(baseline_amps) - np.min(baseline_amps))

    # Feature 1: NEC (full window)
    edges_rr = np.arange(0.0, 3000.0 + 25.0, 25.0)
    edges_drr = np.arange(-2000.0, 2000.0 + 25.0, 25.0)
    nec = _hist2d_nonzero(rr[1:], diff_rr, edges_rr, edges_drr) if len(diff_rr) > 0 else 0.0

    # Feature 19: Middle NEC
    mid_beats = 32
    bw = 50.0
    edges_rr_bw = np.arange(0.0, 3000.0 + bw, bw)
    edges_drr_bw = np.arange(-2000.0, 2000.0 + bw, bw)
    if n >= mid_beats:
        start_0 = (n - mid_beats) // 2
        end_0 = start_0 + mid_beats
        rr_mid = rr[start_0:end_0]
        if len(rr_mid) >= 2:
            nec_mid = _hist2d_nonzero(rr_mid[1:], np.diff(rr_mid), edges_rr_bw, edges_drr_bw)
        else:
            nec_mid = 0.0
    else:
        nec_mid = nec

    # Features 2, 4, 5, 6, 7
    rel_std = std_rr / (ref_rr + _EPS)
    rel_iqr = iqr_rr / (ref_rr + _EPS)
    rel_std_qrs = std_qrs_amp / (ref_amp + _EPS)
    rel_baseline_mean = baseline_mean / (ref_amp + _EPS)
    rel_baseline_range = baseline_range / (ref_amp + _EPS)

    # Feature 8: global_high_density
    if len(d_locs) == 0 or abs(mean_qrs_amp) < _EPS or len(sp_amps) == 0:
        global_high_density = 0.0
    else:
        threshold_8 = 0.5 * abs(mean_qrs_amp)
        global_high_density = float(np.sum(np.abs(sp_amps) > threshold_8) / len(d_locs))

    # Feature 9: ectopic_feat
    ectopic_feat = ectopic_percent

    # Features 10, 11, 12: rr_slope, corr_lag1, corr_lag2
    if n >= 10:
        idx_1based = np.arange(1, n + 1, dtype=np.float64)
        slope_val = float(np.polyfit(idx_1based, rr_clean, 1)[0])
        rr_slope = slope_val / (ref_rr + _EPS)
        if n > 2:
            corr_lag1 = _corr1d(rr[:-1], rr[1:])
            if n > 3:
                corr_lag2 = _corr1d(rr[:-2], rr[2:])
            else:
                corr_lag2 = 0.0
        else:
            corr_lag1 = 0.0
            corr_lag2 = 0.0
    else:
        rr_slope = 0.0
        corr_lag1 = 0.0
        corr_lag2 = 0.0

    # Feature 13: non_qrs_high_density
    if len(d_locs) == 0 or abs(mean_qrs_amp) < _EPS or len(sp_amps) == 0:
        non_qrs_high_density = 0.0
    else:
        threshold_13 = 0.3 * abs(mean_qrs_amp)
        det_idx_13 = _nearest_sparse_idx(sp_locs, d_locs)
        margin_pts = 1
        exclude_mask = np.zeros(len(sp_locs), dtype=bool)
        for d in det_idx_13:
            lo = max(0, int(d) - margin_pts)
            hi = min(len(sp_locs), int(d) + margin_pts + 1)
            exclude_mask[lo:hi] = True
        non_qrs_amps = sp_amps[~exclude_mask]
        if len(non_qrs_amps) == 0:
            non_qrs_high_density = 0.0
        else:
            non_qrs_high_density = float(np.sum(np.abs(non_qrs_amps) > threshold_13) / len(d_locs))

    # Features 14 & 15: sparse interval features
    sparse_diff = np.diff(sp_locs)
    if len(sparse_diff) >= 2:
        mean_sparse_int = float(np.mean(sparse_diff))
        sparse_int_range = float((np.max(sparse_diff) - np.min(sparse_diff)) / (mean_sparse_int + _EPS))
        if len(sparse_diff) > 3:
            corr_lag1_sparse = _corr1d(sparse_diff[:-1], sparse_diff[1:])
        else:
            corr_lag1_sparse = 0.0
    else:
        sparse_int_range = 0.0
        corr_lag1_sparse = 0.0

    # Feature 16: Left-3 / QRS energy ratio (SPARSE DOMAIN)
    if 16 in active_set:
        n_det = len(d_locs)
        if n_det > 2 and len(sp_locs) > 0:
            det_idx_16 = _nearest_sparse_idx(d_locs, sp_locs)
            abs_amps = np.abs(sp_amps)
            M = len(abs_amps)
            c = np.concatenate([[0.0], np.cumsum(abs_amps)])
            left_start = np.maximum(0, det_idx_16 - 3)
            left_end = det_idx_16 - 1
            right_end = np.minimum(M - 1, det_idx_16 + 3)
            left_sum = c[left_end + 1] - c[left_start]       # d = 0 gives c[0] - c[0] = 0, as in MATLAB
            qrs_sum = c[right_end + 1] - c[left_start]
            ok = qrs_sum > 1e-6
            if np.any(ok):
                pwave_ratio = float(np.mean(left_sum[ok] / qrs_sum[ok]))
            else:
                pwave_ratio = 0.5
            pwave_ratio = float(np.clip(pwave_ratio, 0.01, 10.0))
        else:
            pwave_ratio = 0.5
    else:
        pwave_ratio = 0.0

    # Feature 17: Zero-Crossing Density
    if 17 in active_set:
        n_det = len(d_locs)
        if n_det > 0 and len(sp_locs) > 0:
            det_idx_17 = _nearest_sparse_idx(sp_locs, d_locs)
            exclude_mask_17 = np.zeros(len(sp_locs), dtype=bool)
            for d in det_idx_17:
                lo = max(0, int(d) - 1)
                hi = min(len(sp_locs), int(d) + 2)
                exclude_mask_17[lo:hi] = True
            non_qrs_17 = sp_amps[~exclude_mask_17]
            if len(non_qrs_17) >= 2:
                signs = np.sign(non_qrs_17)
                zc_density = float(np.sum(np.abs(np.diff(signs))) / 2.0 / (n_det + _EPS))
            else:
                zc_density = 0.0
            zc_density = float(min(zc_density, 20.0))
        else:
            zc_density = 0.0
    else:
        zc_density = 0.0

    # Feature 18: QRS Amplitude Autocorrelation (Lag-1)
    if 18 in active_set:
        n_det = len(d_locs)
        if n_det >= 5 and len(sp_locs) > 0:
            # as in MATLAB: per sparse sample, index of the nearest detection, then used to index sparse_amps
            det_idx_18 = np.clip(_nearest_sparse_idx(sp_locs, d_locs), 0, len(sp_amps) - 1)
            qrs_amps_seq = sp_amps[det_idx_18]
            if len(qrs_amps_seq) >= 3:
                autocorr_ = float(np.clip(_corr1d(qrs_amps_seq[:-1], qrs_amps_seq[1:]), -1.0, 1.0))
            else:
                autocorr_ = 0.0
        else:
            autocorr_ = 0.0
    else:
        autocorr_ = 0.0

    # Feature 20: Baseline amplitude ratio (>0.05 vs >0.15)
    if 20 in active_set:
        if len(baseline_amps) > 0:
            count_005 = float(np.sum(np.abs(baseline_amps) > 0.05))
            count_015 = float(np.sum(np.abs(baseline_amps) > 0.15))
            if count_015 > 0.0:
                baseline_amp_ratio = count_005 / count_015
            else:
                baseline_amp_ratio = count_005
            baseline_amp_ratio = float(np.clip(baseline_amp_ratio, 1.0, 1e6))
        else:
            baseline_amp_ratio = 1.0
    else:
        baseline_amp_ratio = 0.0

    # Feature 21: Severe Noise Fraction (Baseline Only)
    if len(baseline_amps) > 0:
        noise_samples = float(np.sum(np.abs(baseline_amps) > noise_thresh))
        severe_noise_frac = noise_samples / n
    else:
        severe_noise_frac = 0.0

    feat_all = np.array([
        nec, rel_std, pnn50, rel_iqr, rel_std_qrs,
        rel_baseline_mean, rel_baseline_range, global_high_density,
        ectopic_feat, rr_slope, corr_lag1, corr_lag2,
        non_qrs_high_density, sparse_int_range, corr_lag1_sparse,
        pwave_ratio, zc_density, autocorr_, nec_mid, baseline_amp_ratio,
        severe_noise_frac,
    ], dtype=np.float64)
    return np.nan_to_num(feat_all, nan=0.0, posinf=0.0, neginf=0.0)


def n_windows(beats, nbeat):
    """assemble_training_data.m: floor((numel(det) - 1) / window_size), none if fewer than window_size + 1 beats."""
    return (len(beats) - 1) // nbeat if len(beats) >= nbeat + 1 else 0


def window_features(beats, si, sv, fs, nbeat, noise_mv):
    """Window features; the Numba port (sig_numba, float32-identical, about 24x faster) when FAST_FEATURES is True."""
    if FAST_FEATURES:
        from .sig_numba import window_features_fast
        return window_features_fast(beats, si, sv, fs, nbeat, noise_mv)
    return window_features_py(beats, si, sv, fs, nbeat, noise_mv)


FAST_FEATURES = True


def window_features_py(beats, si, sv, fs, nbeat, noise_mv):
    """Window w spans beats s..s+nbeat (nbeat RR intervals, last beat shared with the next window); its 10 Hz samples
    are those in [beats[s], beats[s+nbeat]), as in assemble_training_data.m."""
    nw = n_windows(beats, nbeat)
    X = np.zeros((nw, 21), dtype=np.float64)
    rr_all = np.diff(beats) / float(fs) * 1000.0
    for k in range(nw):
        s = k * nbeat
        det_win = beats[s:s + nbeat + 1]
        lo = int(np.searchsorted(si, beats[s], side="left")); hi = int(np.searchsorted(si, beats[s + nbeat], side="left"))
        X[k] = extract_features_window(rr_ms=rr_all[s:s + nbeat], sparse_locs=si[lo:hi], sparse_amps=sv[lo:hi],
                                       det_locs=det_win, fs=fs, amp_thresh=0.0, active_idx=list(range(1, 22)),
                                       noise_thresh=noise_mv)
    return X


def window_labels(beats, nw, nbeat, ann):
    """1 AF, 0 non-AF, -1 unlabelled (excluded). 'beats' databases: annotated beats in [t_start, t_end); AF if more
    than half are AF/AFL; labelled if there are any and at least half follow the first rhythm mark (p01 label_mask).
    'intervals' databases (episodes): detected beats of the window inside an episode, majority rule."""
    if nw == 0:
        return np.zeros(0, np.int8)
    st = beats[0:nw * nbeat:nbeat]; en = beats[nbeat:nw * nbeat + 1:nbeat]
    if str(ann["mode"]) == "beats":
        rb, raf, fm = ann["ref_beats"], ann["ref_af"].astype(np.int64), int(ann["first_mark"])
        lo = np.searchsorted(rb, st, "left"); hi = np.searchsorted(rb, en, "left"); n = hi - lo
        cs = np.r_[0, np.cumsum(raf)]; af = cs[hi] - cs[lo]
        # label_mask compares 1-based beats (rb + 1) with the 0-based mark sample: rb + 1 >= fm  <=>  rb >= fm - 1
        ndef = np.maximum(hi - np.maximum(lo, np.searchsorted(rb, fm - 1, "left")), 0)
        return np.where((n > 0) & (ndef >= 0.5 * n), (af > 0.5 * n).astype(np.int8), -1).astype(np.int8)
    a0, a1 = ann["af_start"], ann["af_end"]; k = np.searchsorted(a0, beats, "right") - 1
    inside = (k >= 0) & (beats < a1[np.clip(k, 0, None)]) if len(a0) else np.zeros(len(beats), bool)
    cs = np.r_[0, np.cumsum(inside)]; w = np.arange(nw)
    return ((cs[w * nbeat + nbeat] - cs[w * nbeat]) > 0.5 * nbeat).astype(np.int8)


# ----------------------------------------------------------------------------------------------- worker
_G = {}


def init_worker(cfg, sems=None):
    from . import noise
    _G["guard"] = noise.load_guard(noise.guard_path(cfg)); _G["sems"] = sems or {}
    det, warm = build_detector(cfg["detectors"][cfg["detector"]])
    if warm:
        try:
            warm()                                        # trigger numba compilation once per worker
        except Exception:
            pass
    _G.update(cfg=cfg, det=det)


def process_record(task):
    """task (db, name): read the record from the store. (db, name, loc): convert the raw record in memory (no .sig.npy;
    the small .ann.npz is still written), with at most ingest_workers conversions of that database at a time."""
    cfg = _G["cfg"]; db, name = task[0], task[1]; store = os.path.join(cfg["paths"]["store"], db)
    if len(task) == 3:
        from . import data
        sem = _G["sems"].get(db)
        if sem is not None:
            sem.acquire()
        try:
            r = data.convert(cfg["databases"][db], name, task[2])
        finally:
            if sem is not None:
                sem.release()
        data.save_ann(store, name, r); x = r.pop("sig"); ann = r
    else:
        x = np.load(os.path.join(store, name + ".sig.npy"), mmap_mode="r"); ann = np.load(os.path.join(store, name + ".ann.npz"))
    return _features_of(db, name, x, ann, cfg)


def _features_of(db, name, x, ann, cfg):
    fs = float(ann["fs"]); nb = cfg["windows"]["beats"]
    beats, si, sv = detect_record(x, fs, cfg["sparse"], _G["det"])
    nw = n_windows(beats, nb); y = window_labels(beats, nw, nb, ann)
    X = window_features(beats, si, sv, fs, nb, cfg["windows"]["noise_mv"])
    from . import noise
    g = noise.estimate(noise.window_measures(np.asarray(beats, np.int64), np.asarray(si, np.int64), np.asarray(sv, np.float64), float(fs), nb), _G.get("guard"))
    X = np.c_[X, g]                                                                      # column GUARD_COL
    keep = y >= 0
    t0 = beats[0:nw * nb:nb] / fs; t1 = beats[nb:nw * nb + 1:nb] / fs                   # [det(start), det(start+nb)) in s
    return dict(db=db, name=name, X=X[keep].astype(np.float32), y=y[keep], t0=t0[keep], t1=t1[keep], n_beats=len(beats), n_unlab=int((~keep).sum()))
