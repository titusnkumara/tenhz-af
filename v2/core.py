"""tenhz-af v2.2: model code (model.json sha256 3558dfc2...; v2.1 is model_v2.1.json, sha256 f5de2e91...).

v2.2 is v2.1 with its two externally chosen operating-point settings removed: no offset, identity link. Set the
environment variable TENHZ_AF_V2_MODEL to the path of model_v2.1.json to run v2.1 exactly as released.

Per 64-beat window: one logistic unit on five RR-interval features (weights fitted on MITDB), plus timing evidence from the
10 Hz min-max stream (how consistently the most negative stored point before each QRS falls at the same time, and how
large the pre-QRS activity is), a logistic fitted on noisy copies of MITDB (v2/fit_timing.py). Then the
per-recording stage shared with the paper model (afpipe.model): density-valley recalibration, the noise ramp (all AF
evidence scaled by the 10 Hz noise estimate), a 2-state Viterbi pass, and the heart-rate and noise overrides.

    out = predict_record(beats, si, sv, fs)        # beats, stream positions (native samples), stream values (mV), fs (Hz)

Most users call v2.detect(ecg, fs) instead, which builds the beats and the stream from a raw ECG.
`keep` restricts the stage to the windows that are scored (the convention of the development tables)."""
import json, os
import numpy as np
from numba import njit
from afpipe import model, noise, sig

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.environ.get("TENHZ_AF_V2_MODEL", os.path.join(HERE, "model.json"))
AB = json.load(open(MODEL_FILE))
M = AB["interval_model"]; TM = AB["timing"]; S = M["senior"]; NR = AB["noise_ramp"]
GUARD = noise.load_guard(os.path.join(HERE, "guard_titen.csv"))
NB = 64


@njit(cache=True)
def _corr(a, b):
    da = a - a.mean(); db = b - b.mean(); den = np.sqrt((da * da).sum() * (db * db).sum())
    return (da * db).sum() / den if den > 1e-12 else 0.0


@njit(cache=True)
def _fold_pattern(rr, prem, comp):
    n = len(rr); out = np.empty(n); c = 0; i = 0
    while i < n:
        lo = max(0, i - 4); hi = min(n, i + 5); lm = np.median(rr[lo:hi])
        if i + 1 < n and rr[i] < prem * lm and rr[i + 1] > comp * rr[i]:
            s = rr[i] + rr[i + 1]; k = int(np.floor(s / lm + 0.5)); k = 1 if k < 1 else k
            out[c] = s / k; c += 1; i += 2
        else:
            out[c] = rr[i]; c += 1; i += 1
    return out[:c]


@njit(cache=True)
def _nec_rel(x):
    n = len(x); occ = np.zeros((48, 64), np.bool_); c = 0
    for i in range(n - 1):
        a = int(x[i + 1] / 0.04); b = int((x[i + 1] - x[i] + 1.28) / 0.04)
        a = 0 if a < 0 else (47 if a > 47 else a); b = 0 if b < 0 else (63 if b > 63 else b)
        if not occ[a, b]:
            occ[a, b] = True; c += 1
    return c


@njit(cache=True)
def _sampen(x):
    n = len(x); A = 0; B = 0
    for i in range(n - 1):
        for j in range(i + 1, n - 1):
            if abs(x[i] - x[j]) <= 0.05:
                B += 1
                if abs(x[i + 1] - x[j + 1]) <= 0.05:
                    A += 1
    return -np.log((A + 1.0) / (B + 1.0))


@njit(cache=True)
def window_features(beats, fs, nbeat, nw, prem, comp, minlen):
    """Per window: [p_nec_rel, sampen, p_ac2_x, fastp65, slowsmp] from the RR intervals alone."""
    X = np.zeros((nw, 5))
    for w in range(nw):
        s = w * nbeat; rr = np.diff(beats[s:s + nbeat + 1]) / fs; m = np.median(rr); x = rr / m
        a = _fold_pattern(rr, prem, comp); xa = a / np.median(a) if len(a) >= minlen else x
        X[w, 0] = _nec_rel(xa); X[w, 1] = _sampen(x); X[w, 2] = _corr(xa[:-2], xa[2:])
        X[w, 3] = max(0.0, 0.65 - m); X[w, 4] = max(0.0, m - 0.8) * max(0.0, _corr(x[:-1], x[1:]))
    return X


@njit(cache=True)
def severe_noise_frac(beats, si, sv, nbeat, nw, thr):
    """The reference pipeline's feature 21: 10 Hz samples more than 2 samples from any beat of the window with |amp| > thr, per RR interval."""
    out = np.zeros(nw)
    for w in range(nw):
        b0 = beats[w * nbeat]; b1 = beats[(w + 1) * nbeat]; lo = np.searchsorted(si, b0); hi = np.searchsorted(si, b1); c = 0
        j = w * nbeat
        for k in range(lo, hi):
            t = si[k]
            while j < (w + 1) * nbeat and beats[j + 1] <= t:
                j += 1
            d = min(abs(t - beats[j]), abs(beats[min(j + 1, (w + 1) * nbeat)] - t))
            if d > 2 and abs(sv[k]) > thr:
                c += 1
        out[w] = c / nbeat
    return out


def window_logit(F):
    V = (np.clip(F, M["lo"], M["hi"]) - np.array(M["mu"])) / np.array(M["sd"])
    return V @ np.array(M["weights"]) + M["bias"] - M["offset"]


def evidence_prob(z):
    L = M["link"]; e = np.where(z >= 0, L["sp"] * np.abs(z) ** L["gp"], -L["sn"] * np.abs(z) ** L["gn"])
    return 1 / (1 + np.exp(-np.clip(e, -30, 30)))


# ------------------------------------------------------------------------------------------------ timing evidence
def _prev_points(b, si, sv, fs, gap_ms, span_ms, n_points):
    """The n_points stream points that end gap_ms before each beat: offset to the beat (ms), value, and whether inside the span."""
    j = np.searchsorted(si, b - int(round(gap_ms * fs / 1000.0)), side="right"); k = j[:, None] - np.arange(1, n_points + 1)[None, :]; ok = k >= 0
    k = np.clip(k, 0, len(si) - 1); off = (b[:, None] - si[k]) * 1000.0 / fs
    return off, sv[k], ok & (off >= gap_ms) & (off < gap_ms + span_ms)


def timing_features(beats, si, sv, fs, nw):
    """Per window: (c, amp). c: share of beats whose most negative pre-QRS stream point falls in the window's modal 30 ms slot
    (NaN with fewer than min_beats usable beats). amp: 90th percentile over beats of the largest |value| before the QRS, relative
    to the median |QRS value|."""
    b = beats[:nw * NB]; nbin = int(TM["span_ms"] / TM["bin_ms"]); r = np.arange(len(b))
    off, val, inr = _prev_points(b, si, sv, fs, TM["gap_ms"], TM["span_ms"], TM["n_points"])
    bins = np.clip(((off - TM["gap_ms"]) / TM["bin_ms"]).astype(np.int64), 0, nbin - 1); m = np.where(inr, -val, -np.inf).argmax(1)
    bb = bins[r, m].reshape(nw, NB); valid = inr.any(1).reshape(nw, NB)
    H = np.zeros((nw, nbin)); w = np.repeat(np.arange(nw), NB).reshape(nw, NB); np.add.at(H, (w[valid], bb[valid]), 1.0)
    Ssum = sum(H[:, i:nbin - TM["slot_bins"] + 1 + i] for i in range(TM["slot_bins"])); n = valid.sum(1)
    c = np.where(n >= TM["min_beats"], Ssum.max(1) / np.maximum(n, 1), np.nan)
    off2, val2, inr2 = _prev_points(b, si, sv, fs, TM["amp_gap_ms"], TM["amp_span_ms"], TM["n_points"])
    pa = np.where(inr2, np.abs(val2), 0.0).max(1).reshape(nw, NB)
    jq = np.clip(np.searchsorted(si, b), 1, len(si) - 1); jq = np.where(np.abs(si[jq - 1] - b) <= np.abs(si[jq] - b), jq - 1, jq)
    amp = np.percentile(pa, TM["amp_percentile"], axis=1) / (np.median(np.abs(sv[jq]).reshape(nw, NB), 1) + 1e-9)
    return c, amp


def timing_evidence(c, amp):
    """Log-odds added per window: a logistic of AF on (c, amp), fitted on noisy copies of MITDB with the AF prior removed
    (model.json timing.lr; v2/fit_timing.py). Windows without a timing opinion (c NaN) get 0. Replaces v2.0's hand-set
    mapping (centre, scale, cap, record gate, amplitude cut-off), whose constants stay in model.json unused."""
    L = TM["lr"]; ok = np.isfinite(c)
    e = L["b0"] + L["b_c"] * (np.nan_to_num(c) - L["mu"][0]) / L["sd"][0] + L["b_amp"] * (np.asarray(amp) - L["mu"][1]) / L["sd"][1]
    return np.where(ok, e, 0.0)


# ------------------------------------------------------------------------------------------------ stage and record-level entry
def noise_weight(guard):
    """Weight of all AF evidence (recalibrated log-odds plus timing evidence) by the window's 10 Hz noise estimate: 0 at or below
    NR["zero_db"], 1 at or above NR["full_db"], linear between. Both ends come from noisy copies of MITDB (see sky_AB_model.json)."""
    return np.clip((np.asarray(guard, np.float64) - NR["zero_db"]) / (NR["full_db"] - NR["zero_db"]), 0.0, 1.0)


def decide(z, guard, nz, t0, t1, post=None):
    """The per-recording stage on one recording: recalibration, then the log-odds plus `post` are scaled by noise_weight, then the HMM and overrides."""
    if len(z) == 0:
        return np.zeros(0, bool)
    qq = np.clip(model.recalibrate(evidence_prob(z), S), 1e-6, 1 - 1e-6); w = noise_weight(guard)
    q = 1 / (1 + np.exp(-w * (np.log(qq / (1 - qq)) + (0.0 if post is None else post))))
    return model.overrides(model.viterbi2(q, S["hmm"][0], S["hmm"][1]), t1 - t0, nz, S)


def record_arrays(beats, si, sv, fs):
    """Everything computed from the 10 Hz stream for all windows of one recording."""
    beats = np.asarray(beats, np.int64); si = np.asarray(si, np.int64); sv = np.asarray(sv, np.float64); fs = float(fs); nw = sig.n_windows(beats, NB)
    if nw == 0:
        e = np.zeros(0); return dict(nw=0, z=e, guard=e, nz=e, c=e, amp=e, t0=e, t1=e)
    P = M["feature_params"]; z = window_logit(window_features(beats, fs, NB, nw, P["prem"], P["comp"], P["minlen"]))
    guard = noise.estimate(noise.window_measures(beats, si, sv, fs, NB), GUARD); nz = severe_noise_frac(beats, si, sv, NB, nw, 1.0)
    c, amp = timing_features(beats, si, sv, fs, nw) if len(si) >= 8 else (np.full(nw, np.nan), np.zeros(nw))
    return dict(nw=nw, z=z, guard=np.asarray(guard, np.float64), nz=nz, c=c, amp=amp, t0=beats[0:nw * NB:NB] / fs, t1=beats[NB:nw * NB + 1:NB] / fs)


def predict_record(beats, si, sv, fs, keep=None):
    """AF decision per 64-beat window. Returns dict(pred, t0, t1): decisions and window start/end times (s)."""
    R = record_arrays(beats, si, sv, fs); k = np.ones(R["nw"], bool) if keep is None else np.asarray(keep, bool)[:R["nw"]]
    z, guard, nz, t0, t1 = R["z"][k], R["guard"][k], R["nz"][k], R["t0"][k], R["t1"][k]
    post = timing_evidence(R["c"][k], R["amp"][k]) if len(z) else np.zeros(0)
    return dict(pred=decide(z, guard, nz, t0, t1, post), t0=t0, t1=t1)
