"""Exact port of the paper's MATLAB MinEl.m (af-10hz-fairgame/src/MinEl.m) and the detection step of detect_qrs.m.

minel_matlab(idx, val, fs) is an afpipe sparse-input detector: idx/val are the 10 Hz min-max samples (native sample
positions, band-passed amplitudes in mV). MinEl runs on val at Fs_det = 10 Hz, detections are mapped back to idx,
and the fixed 0.05 mV amplitude gate of detect_qrs.m is applied. The 250 ms refractory pass happens in detect_record.
"""
import numpy as np

HIGH_FACTOR, LOW_FACTOR, RR_TOL = 1.3, 0.7, 0.3
WIN_LEN_SEC, PERC, HEIGHT_THRESH = 11, 97, 0.104
ALPHA, MIN_DIST, BETA = 0.425, 2, 0.06
WIN_BEAT, WIN_QRS = 12, 3
AMP_THRESH = 0.05                       # detect_qrs.m: keep = abs(det_amps) >= AMP_THRESH


def _conv_same(x, w):
    """MATLAB conv(x, ones(1,w)/w, 'same')."""
    full = np.convolve(x, np.ones(w) / w)
    start = w // 2
    return full[start:start + len(x)]


def _matlab_prctile(x, p):
    """MATLAB prctile: midpoint percentiles (i-0.5)/n, clamped at the ends."""
    return float(np.percentile(x, p, method="hazen"))


def minel_core(ecg, fs):
    """Port of MinEl.m. Returns (0-based indices into ecg, amplitudes)."""
    ecg = np.asarray(ecg, dtype=np.float64).ravel()
    if len(ecg) < WIN_BEAT + 10:
        return np.zeros(0, np.int64), np.zeros(0)
    ekg_abs = np.abs(ecg)
    ma_qrs = _conv_same(ekg_abs, WIN_QRS)
    ma_beat = _conv_same(ekg_abs, WIN_BEAT)
    hybrid = ALPHA * ekg_abs + (1 - ALPHA) * ma_qrs
    thr1 = ma_beat + BETA * np.mean(ekg_abs)
    mask = hybrid > thr1
    d = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(d == 1); ends = np.flatnonzero(d == -1) - 1
    if len(starts) == 0:
        return np.zeros(0, np.int64), np.zeros(0)
    cand_locs = np.empty(len(starts), np.int64); cand_amps = np.empty(len(starts))
    for i, (s, e) in enumerate(zip(starts, ends)):
        seg = ecg[s:e + 1]; j = int(np.argmax(seg))      # MATLAB max: first occurrence, signed maximum
        cand_amps[i] = seg[j]; cand_locs[i] = s + j
    window_len = min(len(ecg), int(round(WIN_LEN_SEC * fs)))
    base_thresh = HEIGHT_THRESH * _matlab_prctile(ecg[len(ecg) - window_len:], PERC)
    valid = np.abs(cand_amps) > base_thresh
    cand_locs, cand_amps = cand_locs[valid], cand_amps[valid]
    if len(cand_locs) == 0:
        return np.zeros(0, np.int64), np.zeros(0)
    o = np.argsort(cand_locs, kind="stable"); cand_locs, cand_amps = cand_locs[o], cand_amps[o]
    out_l, out_a, rr = [], [], []
    for t, a in zip(cand_locs, cand_amps):
        if len(out_l) >= 2 and len(rr) >= 1:
            med = float(np.median(rr)); dev = abs(t - (out_l[-1] + med)) / med
        else:
            dev = np.nan
        mult = LOW_FACTOR if (np.isnan(dev) or dev <= RR_TOL) else HIGH_FACTOR
        if out_l and (t - out_l[-1]) < MIN_DIST:
            continue
        if a > mult * base_thresh:
            out_l.append(int(t)); out_a.append(float(a))
            if len(out_l) >= 2:
                rr.append(out_l[-1] - out_l[-2])
                if len(rr) > 10:
                    rr.pop(0)
    return np.asarray(out_l, np.int64), np.asarray(out_a)


def minel_matlab(idx, val, fs):
    """afpipe sparse detector: MinEl on the 10 Hz sequence, mapped to native samples, 0.05 mV gate."""
    idx = np.asarray(idx, np.int64).ravel(); val = np.asarray(val, np.float64).ravel()
    pt, amp = minel_core(val, 10.0)                       # Fs_det = round(Fs / divisor) = 10 for every database
    if len(pt) == 0:
        return np.zeros(0, np.int64)
    keep = np.abs(amp) >= AMP_THRESH
    return idx[pt[keep]]
