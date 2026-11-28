"""tenhz: MinEl and TiTen QRS detection from a 10 Hz min-max representation
of the ECG (Numba-compiled). Detections are moved to the R extremum of each QRS
with a per-record polarity (snap=True, default); snap=False, recover=False gives
detections identical to the published reference.

    >>> import tenhz
    >>> r = tenhz.detect(ecg, fs)                       # MinEl (default)
    >>> r.locations                                     # 0-based R-peak sample indices
    >>> r.peaks                                         # ECG values there
    >>> locs = tenhz.qrs_locations(ecg, fs, "titen")    # indices only

Offline processing (zero-phase bandpass). The first call in a fresh environment
compiles the kernels (a few seconds); later runs load them from Numba's cache.
Call tenhz.warmup() first if you are timing.
"""
from collections import namedtuple

import numpy as np

from . import fusion as _fusion
from .detectors import run_chain
from .params import PARAMS

__all__ = ["detect", "qrs_locations", "QRS", "parameters", "warmup", "DETECTORS", "EXPLORATORY", "ALL_DETECTORS"]
__version__ = "2.2.0"

DETECTORS = ("minel", "titen")          # the published detectors
EXPLORATORY = ("fusion",)                # opt-in: detect(..., "fusion")
ALL_DETECTORS = DETECTORS + EXPLORATORY

QRS = namedtuple("QRS", ["locations", "peaks"])
QRS.__doc__ = "R peaks: locations (0-based sample indices, int64) and peaks (ECG values there)."


def parameters():
    """Published parameters (band, filter order, detector settings), as a copy."""
    import copy
    return copy.deepcopy(PARAMS)


def detect(ecg, fs=None, detector="minel", *, sampling_rate=None, snap=True, recover=True):
    """Detect R peaks in a single-lead ECG.

    ecg      : 1-D array-like, one lead (mV) at its native sampling rate
    fs       : sampling rate in Hz (``sampling_rate=`` is accepted as an alias)
    detector : "minel" (default), "titen", or "fusion" (exploratory, not in the paper's
               published results: MinEl+TiTen on one shared stream with an RR decoder)
    snap     : move each detection to the R extremum of its QRS, with the record's QRS polarity decided
               from its first minute (default True; False = published detections)

    recover  : TiTen (and the TiTen branch of fusion) only. If no beat is accepted for 20 s, its signal level is capped at
               the largest peak seen since, so a large transient cannot silence it for the rest of the record (default
               True; False = the detections of versions up to 2.1.0)

    Returns QRS(locations, peaks).
    """
    fs = fs if fs is not None else sampling_rate
    if fs is None:
        raise ValueError("give the sampling rate as fs or sampling_rate")
    fs = float(fs)
    x = np.asarray(ecg, dtype=float).squeeze()
    if x.ndim != 1:
        raise ValueError("ecg must be one lead (1-D)")
    if len(x) < 10 * fs:
        raise ValueError("ecg must be at least 10 s long")
    if not np.all(np.isfinite(x)):
        raise ValueError("ecg contains NaN or Inf (replace them, e.g. with 0, first)")
    key = str(detector).lower()
    if key not in ALL_DETECTORS:
        raise ValueError(f"detector must be one of {ALL_DETECTORS}, not {detector!r}")
    band = _fusion.FUSION["band"] if key == "fusion" else PARAMS[key]["band"]
    if fs <= 2 * band[1]:
        raise ValueError(f"fs = {fs:g} Hz is too low for the {band[0]}-{band[1]} Hz band")
    loc = (_fusion.run_chain(x, fs, snap, recover) if key == "fusion" else run_chain(x, fs, key, snap, recover)).astype(np.int64)
    return QRS(loc, x[loc])


def qrs_locations(ecg, fs, detector="minel", snap=True, recover=True):
    """Only the 0-based R-peak sample indices."""
    return detect(ecg, fs, detector, snap=snap, recover=recover).locations


def warmup():
    """Compile (or load from Numba's cache) every kernel on a short synthetic signal."""
    fs = 250
    t = np.arange(30 * fs) / fs
    x = np.sin(2 * np.pi * 1.2 * t) ** 41 + 0.02 * np.random.default_rng(0).standard_normal(len(t))
    for d in ALL_DETECTORS:
        detect(x, fs, d)


# ---------------------------------------------------------------------------
# afpipe detector callables (native and 10 Hz sparse interfaces)
# ---------------------------------------------------------------------------
from .detectors import RECOVER_S as _RECOVER_S, minel_detect as _minel_detect, snap_to_r as _snap_to_r, titen_detect as _titen_detect


def _titen_params(recover):
    return dict(PARAMS["titen"]["params"], wd_s=_RECOVER_S) if recover else PARAMS["titen"]["params"]


def _prep_native(ecg, fs, min_hi_hz):
    fs = float(fs)
    if fs <= 2.0 * min_hi_hz:
        raise ValueError(f"fs = {fs:g} Hz is too low for upper cutoff {min_hi_hz} Hz")
    x = np.nan_to_num(np.asarray(ecg, dtype=np.float64)).ravel()
    return x, fs


def minel(ecg, fs):
    """Native-rate MinEl detector: (x, fs) -> 0-based QRS sample indices (int64)."""
    x, fs = _prep_native(ecg, fs, PARAMS["minel"]["band"][1])
    if len(x) <= 6:
        return np.zeros(0, dtype=np.int64)
    return run_chain(x, fs, "minel").astype(np.int64)


def titen(ecg, fs, recover=True):
    """Native-rate TiTen detector: (x, fs) -> 0-based QRS sample indices (int64). recover: see tenhz.detect."""
    x, fs = _prep_native(ecg, fs, PARAMS["titen"]["band"][1])
    if len(x) <= 6:
        return np.zeros(0, dtype=np.int64)
    return run_chain(x, fs, "titen", True, recover).astype(np.int64)


def fusion(ecg, fs, recover=True):
    """Native-rate Fusion (MinEl + TiTen + Viterbi) detector: (x, fs) -> 0-based QRS sample indices (int64). recover: see tenhz.detect."""
    x, fs = _prep_native(ecg, fs, _fusion.FUSION["band"][1])
    if len(x) <= 6:
        return np.zeros(0, dtype=np.int64)
    return _fusion.run_chain(x, fs, True, recover).astype(np.int64)


def minel_sparse(idx, val, fs):
    """Sparse 10 Hz MinEl detector: (idx, val, fs) -> 0-based QRS sample indices (int64)."""
    idx = np.asarray(idx, dtype=np.int64).ravel()
    val = np.asarray(val, dtype=np.float64).ravel()
    if len(idx) == 0:
        return np.zeros(0, dtype=np.int64)
    tsec = (idx + 1) / float(fs)
    loc, _ = _minel_detect(val, 10, PARAMS["minel"]["params"], tsec)
    loc, _ = _snap_to_r(val, loc, tsec)
    return np.unique(idx[loc]).astype(np.int64)


def titen_sparse(idx, val, fs, recover=True):
    """Sparse 10 Hz TiTen detector: (idx, val, fs) -> 0-based QRS sample indices (int64)."""
    idx = np.asarray(idx, dtype=np.int64).ravel()
    val = np.asarray(val, dtype=np.float64).ravel()
    if len(idx) == 0:
        return np.zeros(0, dtype=np.int64)
    tsec = (idx + 1) / float(fs)
    loc, _ = _titen_detect(val, 10, _titen_params(recover), tsec)
    loc, _ = _snap_to_r(val, loc, tsec)
    return np.unique(idx[loc]).astype(np.int64)


def fusion_sparse(idx, val, fs, recover=True):
    """Sparse 10 Hz Fusion detector: (idx, val, fs) -> 0-based QRS sample indices (int64)."""
    idx = np.asarray(idx, dtype=np.int64).ravel()
    val = np.asarray(val, dtype=np.float64).ravel()
    fs = float(fs)
    if len(idx) == 0:
        return np.zeros(0, dtype=np.int64)
    tsec = (idx + 1) / fs
    lm, pol = _snap_to_r(val, _minel_detect(val, 10, PARAMS["minel"]["params"], tsec)[0], tsec)
    lt = _titen_detect(val, 10, _titen_params(recover), tsec)[0]
    if len(lt):
        nb = np.stack([np.maximum(lt - 1, 0), lt, np.minimum(lt + 1, len(val) - 1)], axis=1)
        lt = nb[np.arange(len(lt)), np.argmax(pol * val[nb], axis=1)]
    m = np.unique(idx[lm]); t = np.unique(idx[lt])
    P = _fusion.FUSION
    pm, pt = _fusion.pair_flags(m, t, int(round(P["agree_s"] * fs)))
    sig = np.zeros(int(idx.max()) + 1); sig[idx] = pol * val          # amplitudes at the 10 Hz samples (all candidates are among them)
    V = _fusion.decode(m, t, pm, pt, fs, P, sig=sig)
    return _fusion.adaptive(m, t, V, pm, pt, fs, P["win_s"], P["thr"])[0].astype(np.int64)


def fusion_v21(ecg, fs, recover=True):
    """Native-rate Fusion with the 2.1 decoder (tenhz.fusion.FUSION_2_1): the detections of tenhz 2.1.x."""
    x, fs = _prep_native(ecg, fs, _fusion.FUSION_2_1["band"][1])
    if len(x) <= 6:
        return np.zeros(0, dtype=np.int64)
    return _fusion.run_chain(x, fs, True, recover, params=_fusion.FUSION_2_1).astype(np.int64)
