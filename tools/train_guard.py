#!/usr/bin/env python3
"""Fit the 10 Hz noise estimate (afpipe/noise.py) for one QRS detector and write configs/guard_<detector>.csv.

    python tools/train_guard.py --detector titen            # also minel, fusion, or any detector in the config

Training data: MITDB lead 0 without 118 and 119 (the base recordings of the NSTDB test records), 8 noisy copies per
recording. Each copy is cut into 60-180 s segments; 15% stay clean (target 30 dB), the rest get a randomly chosen
excerpt of the NSTDB noise records bw, em or ma (either channel, random sign) at a random SNR between -6 and 24 dB. The
em excerpts avoid the stretches used in 118e*/119e* (300-420 s, 540-660 s, ... every 240 s), so NSTDB stays a clean test.
SNR follows WFDB nst: noise RMS = reference amplitude / 10^(SNR/20); the reference amplitude, 0.80 x the median QRS
peak-to-peak (+/-50 ms around annotated beats), reproduces the 118e*/119e* SNRs within 0.25 dB.
Every copy goes through the configured detector and 10 Hz min-max stream exactly as in the AF pipeline; each 64-beat
window lying at least 95% inside one segment is a training example (time-weighted segment SNR, clipped to [-6, 30]).
Model: the three measures, standardised, degree-2 polynomial, standardised again, ridge (alpha 10); 10 parameters.
Needs: pip install scikit-learn wfdb (both in requirements.txt), and the NSTDB download (python download.py --db nstdb).
"""
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from afpipe import data, noise, sig            # noqa: E402

FS = 360; COPIES = 8; P_CLEAN = 0.15; REF_FACTOR = 0.80
BEAT_SYMS = set("NLRBAaJSVrFejnE/fQ?")
TEST_NOISY = [(t, t + 120) for t in range(300, 1800, 240)]          # em stretches used in 118e*/119e* (s)
_G = {}


def _find(root, name):
    for dp, _, fs in os.walk(root):
        if name + ".hea" in fs and name + ".dat" in fs:
            return os.path.join(dp, name)
    raise SystemExit(f"{name}.hea/.dat not found under {root}")


def noise_pools(nst):
    import wfdb
    pools = {}
    for nm in ("bw", "em", "ma"):
        x = wfdb.rdrecord(_find(nst, nm)).p_signal.astype(np.float64)
        ok = np.ones(len(x), bool)
        if nm == "em":
            for a, b in TEST_NOISY:
                ok[a * FS:min(b * FS, len(x))] = False
        for ch in (0, 1):
            xs = x[:, ch] - x[ok, ch].mean(); pools[(nm, ch)] = (xs, ok, float(xs[ok].std()))
    return pools


def draw_noise(pools, rng, n):
    keys = list(pools); xs, ok, sd = pools[keys[rng.integers(len(keys))]]
    for _ in range(1000):
        s = int(rng.integers(0, len(xs) - n))
        if ok[s:s + n].all():
            return xs[s:s + n] * rng.choice([-1.0, 1.0]) / sd
    raise RuntimeError("no allowed noise excerpt")


def qrs_pp(c, beats):
    s = beats[(beats > 30) & (beats < len(c) - 30)]
    return float(np.median([c[i - 18:i + 18].max() - c[i - 18:i + 18].min() for i in s]))


def synth(rec, rng):
    import wfdb
    path = _find(_G["mitdb"], rec)
    c = wfdb.rdrecord(path).p_signal[:, 0].astype(np.float64); a = wfdb.rdann(path, "atr")
    A = REF_FACTOR * qrs_pp(c, np.array([s for s, y in zip(a.sample, a.symbol) if y in BEAT_SYMS]))
    x = c.copy(); segs = []; t = 0
    while t < len(c):
        e = min(len(c), t + int(rng.uniform(60, 180) * FS))
        if rng.random() < P_CLEAN:
            snr = noise.CLEAN_DB
        else:
            snr = float(rng.uniform(-6, 24)); x[t:e] += draw_noise(_G["pools"], rng, e - t) * A / 10 ** (snr / 20)
        segs.append((t, e, snr)); t = e
    return x, np.array(segs, float)


def init(cfg, det_name, mitdb, nst):
    det, warm = sig.build_detector(cfg["detectors"][det_name])
    if warm:
        try: warm()
        except Exception: pass
    _G.update(cfg=cfg, det=det, mitdb=mitdb, pools=noise_pools(nst))


def job(task):
    rec, k = task; rng = np.random.default_rng(int(rec) * 100 + k)
    x, segs = synth(rec, rng); cfg = _G["cfg"]; nb = cfg["windows"]["beats"]
    beats, si, sv = sig.detect_record(x, FS, cfg["sparse"], _G["det"])
    M = noise.window_measures(np.asarray(beats, np.int64), np.asarray(si, np.int64), np.asarray(sv, np.float64), float(FS), nb)
    nw = len(M); iv = np.c_[beats[0:nw * nb:nb], beats[nb:nw * nb + 1:nb]].astype(float)
    y = np.zeros(nw); pure = np.zeros(nw)
    for i, (a, b) in enumerate(iv):
        ov = np.clip(np.minimum(b, segs[:, 1]) - np.maximum(a, segs[:, 0]), 0, None); w = ov / max(b - a, 1)
        y[i] = (w * segs[:, 2]).sum() / max(w.sum(), 1e-9); pure[i] = w.max() / max(w.sum(), 1e-9)
    ok = np.isfinite(M).all(1)
    return M[ok], y[ok], pure[ok], np.full(ok.sum(), int(rec))


def fit(M, y):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    m = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge(alpha=10)).fit(M, y)
    s1, _, s2, rg = (st[1] for st in m.steps)
    return dict(mean1=s1.mean_, scale1=s1.scale_, mean2=s2.mean_, scale2=s2.scale_, coef=rg.coef_, intercept=float(rg.intercept_))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "..", "configs", "paper.yaml"))
    ap.add_argument("--detector", help="detector name from the config (default: the config's detector)")
    ap.add_argument("--mitdb", help="folder with MITDB .hea/.dat/.atr (default <paths.raw>/mitdb)")
    ap.add_argument("--nstdb", help="folder with NSTDB bw/em/ma (default <paths.raw>/nstdb)")
    ap.add_argument("--out", help="output CSV (default configs/guard_<detector>.csv)")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = data.load_config(a.config); det = a.detector or cfg["detector"]
    if det not in cfg["detectors"]:
        raise SystemExit(f"detector {det!r} is not defined in {a.config}")
    mitdb = a.mitdb or os.path.join(cfg["paths"]["raw"], "mitdb"); nst = a.nstdb or os.path.join(cfg["paths"]["raw"], "nstdb")
    out = a.out or noise.guard_path(dict(cfg, detector=det), det)
    recs = [r for r in open(os.path.join(os.path.dirname(_find(mitdb, "100")), "RECORDS")).read().split() if r not in ("118", "119")]
    tasks = [(r, k) for r in recs for k in range(COPIES)]
    t = time.time(); nw = a.workers or max(1, (os.cpu_count() or 2) - 1)
    with Pool(nw, initializer=init, initargs=(cfg, det, mitdb, nst)) as p:
        R = p.map(job, tasks, chunksize=1)
    M = np.concatenate([r[0] for r in R]); y = np.concatenate([r[1] for r in R]); pure = np.concatenate([r[2] for r in R])
    keep = pure >= 0.95; G = fit(M[keep], np.clip(y[keep], -6, 30))
    old = noise.load_guard(out)
    if old is not None:
        d = max(float(np.max(np.abs(np.r_[old[k]] - np.r_[G[k]]))) for k in ("mean1", "scale1", "mean2", "scale2", "coef", "intercept"))
        print(f"largest difference from the existing {os.path.basename(out)}: {d:.3g}")
    noise.save_guard(out, G, note=f"detector {det}; tools/train_guard.py, {int(keep.sum())} windows from {len(recs)} MITDB recordings x {COPIES} noisy copies")
    print(f"{out}: {int(keep.sum())} training windows, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
