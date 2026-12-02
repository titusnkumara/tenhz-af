"""Score one database with ECGFounder (single lead). python run_ecgfounder.py <data dir> <db> <checkpoint> <out csv.gz> [--model-name NAME]
Per record: int16 uV -> mV, resample to 500 Hz, non-overlapping 10 s windows (5000 samples), official preprocessing per window
(notch 50 Hz, 0.67-40 Hz band-pass, 0.4 s median baseline removal, z-score), sigmoid outputs. proba = max(p(AF), p(AFL)) (class
indices 5 and 32 of tasks.txt; AF labels include flutter everywhere else in this comparison). Window labels: the network harness's
window_labels on the native-rate sample interval of each window. Output columns as afpipe.competitors: model, record, window, t_start,
t_end, label, proba, pred (pred = proba >= 0.5), plus p_af, p_afl."""
import os, sys, glob, time, json, numpy as np, pandas as pd, torch
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "ECGFounder")); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from scipy.signal import resample_poly
from afpipe.competitors import window_labels                       # the paper label rule
FS, WIN, AF, AFL = 500, 5000, 5, 32


def prep(path):
    from util import filter_bandpass
    z = np.load(path); fs = float(z["fs"]); x = z["sig_uv"].astype(np.float64) / 1000.0
    fr = Fraction(FS, int(round(fs))).limit_denominator(1000); y = resample_poly(x, fr.numerator, fr.denominator) if int(round(fs)) != FS else x
    n = len(y) // WIN
    if n == 0: return os.path.basename(path)[:-4], None, None, None
    X = filter_bandpass(y[:n * WIN].reshape(n, WIN), FS); X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    ann = {k: z[k] for k in z.files if k != "sig_uv"}; lo = (np.arange(n) * 10.0 * fs).astype(np.int64); hi = lo + int(10 * fs)
    return os.path.basename(path)[:-4], X.astype(np.float32), window_labels(ann, lo, hi), (lo / fs, hi / fs)


def load_model(ck, dev):
    from net1d import Net1D
    m = Net1D(in_channels=1, base_filters=64, ratio=1, filter_list=[64, 160, 160, 400, 400, 1024, 1024], m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
              kernel_size=16, stride=2, groups_width=16, verbose=False, use_bn=False, use_do=False, n_classes=150)
    try:
        from numpy._core.multiarray import scalar as _sc
    except ImportError:
        from numpy.core.multiarray import scalar as _sc
    allow = [(_sc, "numpy.core.multiarray.scalar"), np.dtype] + [type(np.dtype(t)) for t in ("float64", "float32", "int64", "int32")]
    with torch.serialization.safe_globals(allow):
        c = torch.load(ck, map_location="cpu", weights_only=True)
    sd = c.get("state_dict", c); m.load_state_dict(sd, strict=True); return m.to(dev).eval()


if __name__ == "__main__":
    data_dir, db, ck, out = sys.argv[1:5]; name = sys.argv[sys.argv.index("--model-name") + 1] if "--model-name" in sys.argv else "ECGFounder"
    if os.path.exists(out): print(db, "exists, skipped  # SKIP_EXISTING", flush=True); sys.exit(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; m = load_model(ck, dev); ft = sys.argv[sys.argv.index("--ft") + 1] if "--ft" in sys.argv else None; thr = 0.5
    if ft:                                                       # level 3: fine-tuned single-output head and its frozen threshold
        import torch.nn as nn; m.dense = nn.Linear(m.dense.in_features, 1); m.load_state_dict(torch.load(ft, map_location="cpu", weights_only=True)); m = m.to(dev).eval()
        thr = float(json.load(open(os.path.join(os.path.dirname(ft), "meta.json")))["threshold"])
    files = sorted(glob.glob(os.path.join(data_dir, db, "*.npz")))
    rows, t_model, t0 = [], 0.0, time.time()
    with ProcessPoolExecutor(4 if db == "lithuania" else min(28, os.cpu_count())) as ex:
        for rec, X, lab, (a, b) in ((r[0], r[1], r[2], r[3] if r[3] is not None else (None, None)) for r in ex.map(prep, files, chunksize=1)):
            if X is None: continue
            P = []; t1 = time.time()
            with torch.no_grad():
                for i in range(0, len(X), 512):
                    o = torch.sigmoid(m(torch.from_numpy(X[i:i + 512, None, :]).to(dev))).float().cpu().numpy(); P.append(o[:, [0, 0]] if ft else o[:, [AF, AFL]])
            if dev == "cuda": torch.cuda.synchronize()
            t_model += time.time() - t1; P = np.concatenate(P); q = P.max(1)
            rows.append(pd.DataFrame(dict(model=name, record=rec, window=np.arange(len(X)), t_start=a, t_end=b, label=lab, proba=q, pred=(q >= thr).astype(np.int8), p_af=P[:, 0], p_afl=P[:, 1])))
    T = pd.concat(rows, ignore_index=True); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); T.to_csv(out, index=False)
    hours = len(T) * 10 / 3600; json.dump(dict(db=db, model=name, windows=len(T), hours=hours, model_s=t_model, wall_s=time.time() - t0), open(out.replace(".csv.gz", ".timing.json"), "w"))
    d = T[T.label >= 0]; y = d.label.values == 1; p = d.pred.values == 1; tp = (y & p).sum()
    print(db, name, f"{len(T)} windows ({hours:.0f} h), model {t_model:.0f}s, wall {time.time() - t0:.0f}s; raw F1 {200 * tp / max(2 * tp + (~y & p).sum() + (y & ~p).sum(), 1):.2f}", flush=True)
