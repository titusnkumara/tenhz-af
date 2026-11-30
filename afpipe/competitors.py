"""ArNetECG (raw ECG) and ArNet2 (RR intervals), the pretrained TensorFlow models of aim-lab's AFtoolkit, run on the unified
store under the paper's labels. Needs requirements-arnet.txt (TensorFlow 2.16, Python <= 3.12) and the toolkit:

    git clone -b release https://github.com/aim-lab/AFtoolkit      # inside or next to this repository
    python -m afpipe.competitors -c configs/paper.yaml               # every configured database
    python -m afpipe.competitors -c configs/paper.yaml --db afdb sph  # a subset

Inputs exactly as the toolkit's detection/run_detection.py passes them (signature "predict_fixed"):
  ArNetECG  lead ECG in mV resampled to 200 Hz, non-overlapping 30 s windows; prec_windows = window index, succ_windows =
            windows remaining, glob_lab = 1, ids = record.
  ArNet2    RR intervals (s) from Pan-Tompkins beats (neurokit2 'pantompkins1985'), non-overlapping 60-beat windows;
            prec_windows = index, glob_lab = 1.
Both models need neighbouring windows: with prec_windows = 0 and nothing before it, the exported ArNet2 returns a constant
(0.438) whatever the input, and ArNetECG returns 0 for a lone window. With dup='single' (default) a recording that has a
single window is fed that window twice; dup='all' feeds every window as a duplicated pair (used for CinC 2017 strips).
Labels (paper rule): beat-annotated databases: AF if more than half of the window's reference beats are AF/AFL; no reference
beats, or most of them before the first rhythm mark, = unlabelled. Episode-annotated databases (IRIDIA-AF, CinC): AF if more
than half of the window's time lies in AF episodes.
Output: <results>/competitors/<db>.csv.gz with model, record, window, t_start, t_end, label, proba, pred.
"""
import argparse, glob, json, os, time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import numpy as np
import pandas as pd

from . import data

ECG_FS, ECG_WIN, RR_WIN = 200, 6000, 60


def find_toolkit(path=None):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = [path, os.environ.get("AFTOOLKIT"), os.path.join(here, "AFtoolkit"), os.path.join(os.path.dirname(here), "AFtoolkit")]
    for c in cands:
        if not c:
            continue
        for d in (c, os.path.join(c, "detection")):
            if os.path.isdir(os.path.join(d, "ArNetECG_exported_model")) and os.path.isdir(os.path.join(d, "exported_model")):
                return d
    raise SystemExit("AFtoolkit not found: git clone -b release https://github.com/aim-lab/AFtoolkit  (inside or next to this "
                     "repository), or pass --toolkit / set AFTOOLKIT")


# ----------------------------------------------------------------------------------------------- labels
def labels_beats(ann, lo, hi):
    rb, raf, fm = ann["ref_beats"], ann["ref_af"].astype(np.int64), int(ann["first_mark"])
    a = np.searchsorted(rb, lo, "left"); b = np.searchsorted(rb, hi, "left"); n = b - a
    cs = np.r_[0, np.cumsum(raf)]; af = cs[b] - cs[a]
    ndef = np.maximum(b - np.maximum(a, np.searchsorted(rb, fm - 1, "left")), 0)
    return np.where((n > 0) & (ndef >= 0.5 * n), (af > 0.5 * n).astype(int), -1)


def labels_intervals(ann, lo, hi):
    s, e = ann["af_start"], ann["af_end"]; cover = np.zeros(len(lo))
    for a, b in zip(s, e):
        cover += np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0, None)
    return (cover > 0.5 * (hi - lo)).astype(int)


def window_labels(ann, lo, hi):
    return labels_intervals(ann, lo, hi) if str(ann["mode"]) == "intervals" else labels_beats(ann, lo, hi)


# ----------------------------------------------------------------------------------------------- Pan-Tompkins
def pantompkins(x, fs, chunk_h=1.0, pad_s=5.0):
    """neurokit2 Pan-Tompkins (1985) in 1 h chunks with 5 s overlap; returns sorted unique beat indices."""
    import neurokit2 as nk
    n = len(x); L = int(chunk_h * 3600 * fs); P = int(pad_s * fs); out = []
    for a in range(0, n, L):
        lo, hi = max(0, a - P), min(n, a + L + P)
        seg = np.nan_to_num(np.asarray(x[lo:hi], np.float64))
        if len(seg) < 2 * fs:
            continue
        try:
            c = nk.ecg_clean(seg, sampling_rate=fs, method="pantompkins1985")
            pk = np.asarray(nk.ecg_findpeaks(c, sampling_rate=fs, method="pantompkins1985")["ECG_R_Peaks"], np.int64) + lo
        except Exception:
            continue
        out.append(pk[(pk >= a) & (pk < min(n, a + L))])
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def _pt_job(args):
    store, cache, name = args
    f = os.path.join(cache, name + ".npy")
    if os.path.exists(f):
        return name, np.load(f)
    x = np.load(os.path.join(store, name + ".sig.npy"), mmap_mode="r"); fs = float(np.load(os.path.join(store, name + ".ann.npz"))["fs"])
    b = pantompkins(x, fs); np.save(f, b)
    return name, b


# ----------------------------------------------------------------------------------------------- runner
def _pairs(n, dup):
    """Index map, prec and succ arrays for n windows; dup feeds windows as (w, w) pairs."""
    if dup:
        return np.repeat(np.arange(n), 2), np.tile([0, 1], n).astype(np.int32), np.tile([1, 0], n).astype(np.int32)
    return np.arange(n), np.arange(n, dtype=np.int32), np.arange(n - 1, -1, -1, dtype=np.int32)


def _collapse(q, p, n, dup, how):
    """Back to one value per window. ArNetECG ('mean'): mean probability of the two copies, AF if either copy is AF (each
    copy sees the other as a neighbour). ArNet2 ('second'): the copy that has the other as its preceding window."""
    if not dup:
        return q[:n], p[:n]
    q = q[:2 * n].reshape(n, 2); p = p[:2 * n].reshape(n, 2)
    return (q.mean(1), p.max(1)) if how == "mean" else (q[:, 1], p[:, 1])


def run_db(cfg, db, toolkit, dup="single", workers=None, models=("ArNetECG", "ArNet2")):
    import tensorflow as tf
    data.ensure_signals(cfg, db)
    store = os.path.join(cfg["paths"]["store"], db); names = data.manifest(cfg, db)["records"]
    ecg = tf.saved_model.load(os.path.join(toolkit, "ArNetECG_exported_model")).signatures["predict_fixed"]
    rrm = tf.saved_model.load(os.path.join(toolkit, "exported_model")).signatures["predict_fixed"]
    beats = {}
    if "ArNet2" in models:
        cache = os.path.join(cfg["paths"]["cache"], "pantompkins", db); os.makedirs(cache, exist_ok=True)
        t0 = time.time()
        with ProcessPoolExecutor(workers or cfg["workers"]) as ex:
            beats = dict(ex.map(_pt_job, [(store, cache, n) for n in names], chunksize=1))
        print(f"[{db}] Pan-Tompkins beats: {time.time() - t0:.0f} s", flush=True)
    rows, t_ecg, t_rr = [], 0.0, 0.0
    for name in names:
        ann = dict(np.load(os.path.join(store, name + ".ann.npz"))); fs = float(ann["fs"])
        x = np.load(os.path.join(store, name + ".sig.npy"), mmap_mode="r")
        if "ArNetECG" in models:
            fr = Fraction(ECG_FS, int(round(fs))).limit_denominator(1000)
            if fs != ECG_FS:
                from scipy.signal import resample_poly
                s200 = resample_poly(np.asarray(x, np.float64), fr.numerator, fr.denominator).astype(np.float32)
            else:
                s200 = np.asarray(x, np.float32)
            n = len(s200) // ECG_WIN
            if n:
                d = dup == "all" or (dup == "single" and n == 1); ix, pr, su = _pairs(n, d)
                X = s200[: n * ECG_WIN].reshape(n, ECG_WIN)[ix]; t0 = time.time()
                o = ecg(x=tf.constant(X), prec_windows=tf.constant(pr), succ_windows=tf.constant(su), glob_lab=tf.ones([len(ix)]),
                        ids=tf.constant([f"{name}_{i}" for i in ix] if d else [name] * len(ix)))
                t_ecg += time.time() - t0
                q, p = _collapse(np.asarray(o["probs"]).ravel(), np.asarray(o["pred"]).ravel(), n, d, "mean")
                lo = (np.arange(n) * 30.0 * fs).astype(np.int64); hi = lo + int(30 * fs); lab = window_labels(ann, lo, hi)
                rows.append(pd.DataFrame(dict(model="ArNetECG", record=name, window=np.arange(n), t_start=lo / fs, t_end=hi / fs,
                                              label=lab, proba=q.astype(np.float32), pred=p.astype(np.int8))))
        if "ArNet2" in models:
            b = beats[name]; rr = np.diff(b) / fs; m = len(rr) // RR_WIN
            if m:
                d = dup == "all" or (dup == "single" and m == 1); ix, pr, _ = _pairs(m, d)
                X = rr[: m * RR_WIN].reshape(m, RR_WIN).astype(np.float32)[ix]; t0 = time.time()
                o = rrm(x=tf.constant(X), prec_windows=tf.constant(pr), glob_lab=tf.ones([len(ix)]),
                        ids=tf.constant([f"{name}_{i}" for i in ix] if d else [name] * len(ix)))
                t_rr += time.time() - t0
                q, p = _collapse(np.asarray(o["probs"]).ravel(), np.asarray(o["pred"]).ravel(), m, d, "second")
                lo = b[np.arange(m) * RR_WIN]; hi = b[(np.arange(m) + 1) * RR_WIN]; lab = window_labels(ann, lo, hi)
                rows.append(pd.DataFrame(dict(model="ArNet2", record=name, window=np.arange(m), t_start=lo / fs, t_end=hi / fs,
                                              label=lab, proba=q.astype(np.float32), pred=p.astype(np.int8))))
    out = os.path.join(cfg["paths"]["results"], "competitors"); os.makedirs(out, exist_ok=True)
    T = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    T.to_csv(os.path.join(out, f"{db}.csv.gz"), index=False)
    with open(os.path.join(out, f"{db}.timing.json"), "w") as f:
        json.dump(dict(arnetecg_inference_s=t_ecg, arnet2_inference_s=t_rr, dup=dup), f)
    for mname in models:
        d = T[(T.model == mname) & (T.label >= 0)] if len(T) else T
        if len(d):
            y = d.label.values == 1; p = d.pred.values == 1; tp, fp, fn, tn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum(), (~y & ~p).sum()
            print(f"[{db}] {mname}: {len(d)} labelled windows, F1 {200 * tp / max(2 * tp + fp + fn, 1):.2f}, Sp {100 * tn / max(tn + fp, 1):.2f}", flush=True)
    return T


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", required=True); ap.add_argument("--db", nargs="*")
    ap.add_argument("--toolkit", help="AFtoolkit folder (default: ./AFtoolkit or ../AFtoolkit)")
    ap.add_argument("--dup", choices=["none", "single", "all"], help="duplicated-window feeding (default: all for cinc2017, else single)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv); cfg = data.load_config(a.config); tk = find_toolkit(a.toolkit)
    dbs = a.db or [d for d in cfg["databases"] if d != "mitdb"]
    todo = [d for d in dbs if not os.path.exists(os.path.join(cfg["paths"]["store"], d, "manifest.json"))]
    if todo:                                                       # same store as the main pipeline (no numba needed here)
        data.ingest(cfg, todo)
    for db in dbs:
        f = os.path.join(cfg["paths"]["results"], "competitors", f"{db}.csv.gz")
        if os.path.exists(f) and not a.force:
            print(f"[{db}] competitor outputs exist ({f}); --force to rerun"); continue
        run_db(cfg, db, tk, a.dup or ("all" if cfg["databases"][db]["fmt"] == "cinc" else "single"))


if __name__ == "__main__":
    main()
