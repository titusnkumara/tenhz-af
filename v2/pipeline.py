"""tenhz-af v2: AF detection from one raw ECG lead.

    from v2 import detect
    out = detect(ecg_mv, fs)          # 1-D array in millivolts, sampling rate in Hz (any rate the paper databases use: 128-500 Hz)
    out["af"]                         # bool per 64-beat window
    out["t_start"], out["t_end"]      # window start and end (s)
    out["beats"]                      # detected beats (sample indices)
    out["af_burden"]                  # share of analysed time in AF

What happens: the TiTen detector finds beats on a 10 Hz min-max representation of the 8-25 Hz band-passed ECG
(afpipe.sig.detect_record, the paper's front end); the stream is turned upright by the QRS polarity; v2.core then decides
each 64-beat window. Recordings shorter than 64 beats give no windows. The input must be in millivolts: the noise checks
use absolute amplitudes."""
import numpy as np
from afpipe import sig
from . import core

SPARSE = dict(target_hz=10, chunk_min=45, band=[8, 25], refractory_s=0.25, orient_upright=True)   # = configs/paper.yaml sparse
DETECTOR = dict(kind="external", module="afpipe.tenhz", function="titen", input="native", args={}, warmup=True)
_DET = {}


def beat_detector():
    """The TiTen detector (built once per process)."""
    if "det" not in _DET:
        det, warm = sig.build_detector(DETECTOR)
        if warm:
            try:
                warm()
            except Exception:
                pass
        _DET["det"] = det
    return _DET["det"]


def stream(ecg_mv, fs):
    """Beats, stream positions and stream values (native samples; values in mV, upright) from a raw ECG."""
    return sig.detect_record(np.asarray(ecg_mv, np.float64), float(fs), SPARSE, beat_detector())


def detect(ecg_mv, fs):
    """AF decision per 64-beat window of one ECG lead (mV, fs in Hz)."""
    beats, si, sv = stream(ecg_mv, fs)
    out = core.predict_record(beats, si, sv, float(fs))
    af = np.asarray(out["pred"], bool); t0, t1 = np.asarray(out["t0"]), np.asarray(out["t1"]); dur = t1 - t0
    burden = float((dur * af).sum() / dur.sum()) if len(dur) else float("nan")
    return dict(af=af, t_start=t0, t_end=t1, beats=beats, af_burden=burden)
