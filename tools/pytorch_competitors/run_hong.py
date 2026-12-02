"""Score one database with the released Hong et al. Net1D (CinC 2017, github.com/hsd1503/resnet1d trained_model/model.pth,
sha256 65efeca3...a440). python run_hong.py <data dir> <db> <checkpoint> <out csv.gz>
Per record: int16 uV -> mV, resample to 300 Hz (CinC rate), non-overlapping 10 s windows (3000 samples = the repo's window_size),
z-score per window (the repo z-scores each 9-61 s CinC recording; per-window is the equivalent for long records), softmax over
N/A/O/~ (labels 0/1/2/3 in util.read_data_physionet_4); proba = p(A). Output columns as run_ecgfounder.py, plus p_n, p_o, p_noise."""
import os, sys, glob, time, json, numpy as np, pandas as pd, torch
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "resnet1d_hong")); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from scipy.signal import resample_poly
from afpipe.competitors import window_labels                       # the paper label rule
FS, WIN = 300, 3000

def prep(path):
    z = np.load(path); fs = float(z["fs"]); x = z["sig_uv"].astype(np.float64) / 1000.0
    fr = Fraction(FS, int(round(fs))).limit_denominator(1000); y = resample_poly(x, fr.numerator, fr.denominator) if int(round(fs)) != FS else x
    n = len(y) // WIN
    if n == 0: return os.path.basename(path)[:-4], None, None, None
    X = y[:n * WIN].reshape(n, WIN); X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    ann = {k: z[k] for k in z.files if k != "sig_uv"}; lo = (np.arange(n) * 10.0 * fs).astype(np.int64); hi = lo + int(10 * fs)
    return os.path.basename(path)[:-4], X.astype(np.float32), window_labels(ann, lo, hi), (lo / fs, hi / fs)

def load_model(ck, dev):
    """ck = state dict extracted from the released pickled Net1D (hong_convert.py); architecture read from that object."""
    from net1d import Net1D
    m = Net1D(in_channels=1, base_filters=64, ratio=1.0, filter_list=[64, 160, 160, 400, 400, 1024, 1024], m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
              kernel_size=16, stride=2, groups_width=16, verbose=False, use_bn=True, use_do=True, n_classes=4)
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True), strict=True); return m.to(dev).eval()


if __name__ == "__main__":
    data_dir, db, ck, out = sys.argv[1:5]; name = "HongNet1D"; nmax = int(sys.argv[sys.argv.index("--max-records") + 1]) if "--max-records" in sys.argv else None
    if os.path.exists(out): print(db, "exists, skipped  # SKIP_EXISTING", flush=True); sys.exit(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; m = load_model(ck, dev); thr = 0.5
    files = sorted(glob.glob(os.path.join(data_dir, db, "*.npz")))[:nmax]
    rows, t_model, t0 = [], 0.0, time.time()
    with ProcessPoolExecutor(4 if db == "lithuania" else min(24, os.cpu_count())) as ex:
        for rec, X, lab, ab in ex.map(prep, files, chunksize=1):
            if X is None: continue
            a, b = ab; P = []; t1 = time.time()
            with torch.no_grad():
                for i in range(0, len(X), 256):
                    P.append(torch.softmax(m(torch.from_numpy(X[i:i + 256, None, :]).to(dev)), 1).float().cpu().numpy())
            if dev == "cuda": torch.cuda.synchronize()
            t_model += time.time() - t1; P = np.concatenate(P); q = P[:, 1]
            rows.append(pd.DataFrame(dict(model=name, record=rec, window=np.arange(len(X)), t_start=a, t_end=b, label=lab, proba=q,
                         pred=(q >= thr).astype(np.int8), p_n=P[:, 0], p_o=P[:, 2], p_noise=P[:, 3])))
            pass
    T = pd.concat(rows, ignore_index=True); os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); T.to_csv(out, index=False)
    hours = len(T) * 10 / 3600; json.dump(dict(db=db, model=name, windows=len(T), hours=hours, model_s=t_model, wall_s=time.time() - t0, device=dev), open(out.replace(".csv.gz", ".timing.json"), "w"))
    d = T[T.label >= 0]; y = d.label.values == 1; p = d.pred.values == 1; tp = (y & p).sum()
    print(db, name, f"{len(T)} windows ({hours:.1f} h), model {t_model:.0f}s, wall {time.time() - t0:.0f}s; raw F1 {200 * tp / max(2 * tp + (~y & p).sum() + (y & ~p).sum(), 1):.2f}", flush=True)
