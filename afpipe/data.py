"""Configuration, parallel download and the unified binary store.

Unified store, one folder per database, two files per record:
  <store>/<db>/<rec>.sig.npy   float32, mV, memory-mappable, at the stored rate (native, or `resample_to`)
  <store>/<db>/<rec>.ann.npz   ref_beats int64, ref_af uint8, first_mark int64, af_start/af_end int64, fs, mode, group
  <store>/<db>/manifest.json   records, fs, hours, groups
mode 'beats'     reference beats with an AF flag per beat (PhysioNet-style databases, SPH, Lithuania)
mode 'intervals' AF episodes as sample intervals (IRIDIA-AF); windows are labelled from the detector's own beats
"""
import glob, json, os
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import numpy as np

DEFAULTS = {"competitors": ["ArNetECG", "ArNet2"], 
    "run_name": "run",
    "paths": {"raw": "data/raw", "store": "data/store", "cache": "data/cache", "results": "results"},
    "workers": 0, "download_threads": 8,
    "detector": "builtin",
    "detectors": {"builtin": {"kind": "builtin", "amp_gate": 0.05, "rel": 0.35}},
    "sparse": {"target_hz": 10, "chunk_min": 45, "band": [8, 25], "refractory_s": 0.25},
    "windows": {"beats": 64, "noise_mv": 1.0},
    "databases": {}, "train": [], "test": [],
    "ensemble": {"n_juniors": 100, "bag": [8, 12], "max_af": 160, "max_nonaf": 160, "nonaf_if_no_af": 120,
                 "val_frac": 0.3, "cv": 10, "seed": 7},
    "senior": {"kde_width": 0.05, "peak_prom": 0.01, "min_windows": 50, "hmm": [0.99, 0.95],
               "hr": [20, 300], "noise_thresh": 2.0, "adaptive": True, "temper": None},
    "eval": {"n_boot": 2000, "seed": 7},
}


def _merge(a, b):
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path):
    import yaml
    with open(path) as f:
        cfg = _merge(DEFAULTS, yaml.safe_load(f) or {})
    base = os.path.dirname(os.path.abspath(path))
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = v if os.path.isabs(v) else os.path.join(base, v)
    for d in cfg["databases"].values():                     # file paths inside database entries: relative to the config file
        for key in ("metadata", "intervals"):
            if d.get(key) and not os.path.isabs(d[key]):
                d[key] = os.path.normpath(os.path.join(base, d[key]))
    cfg["paths"] = {k: os.path.normpath(v) for k, v in cfg["paths"].items()}
    cfg["workers"] = cfg["workers"] or max(1, (os.cpu_count() or 2) - 1)   # 0: all cores but one
    if not cfg["test"]:
        cfg["test"] = list(cfg["databases"])          # test on every database; training ones are flagged in-sample
    return cfg


# ----------------------------------------------------------------------------------------------- download
def download(cfg, only=None, jobs=6):
    """Fetch the configured databases with afpipe.download (parallel, resumable, checksummed) into paths.raw."""
    from . import download as dl
    dbs = [db for db in cfg["databases"] if (not only or db in only)]
    known = [db for db in dbs if db in dl.DATABASES]
    for db in sorted(set(dbs) - set(known)):
        print(f"[{db}] not a known download source; put its files in {os.path.join(cfg['paths']['raw'], db)}")
    if known:
        try:
            dl.main(["--db", *known, "--raw", cfg["paths"]["raw"], "--jobs", str(jobs),
                     "--downloads", os.path.join(os.path.dirname(cfg["paths"]["raw"]), "downloads")])
        except SystemExit as e:
            if e.code:
                raise


# ----------------------------------------------------------------------------------------------- readers
BEAT_SYMS = set("NLRBAaJSrFeVjnE/fQ?")


def _walk_hea(root):
    out = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.endswith(".hea"):
                out[f[:-4]] = dp
    return out


def list_records(d, raw):
    f = d["fmt"]
    if f == "wfdb":
        m = _walk_hea(raw)
        names = sorted(n for n, p in m.items()
                       if os.path.exists(os.path.join(p, n + ".dat")) and os.path.exists(os.path.join(p, n + ".atr")))
        rec_file = os.path.join(raw, "RECORDS")                 # PhysioNet's official record list (also in its ZIPs)
        if not d.get("records") and os.path.exists(rec_file):    # excludes extras such as mitdb's x_mitdb/ folder
            with open(rec_file) as fh:
                listed = {os.path.basename(l.strip()) for l in fh if l.strip()}
            names = [n for n in names if n in listed]
        if d.get("records"):
            names = [n for n in d["records"] if n in names]
        return [(n, m[n]) for n in names]
    if f == "sph":
        return [(n, raw) for n in d["records"]]
    if f == "iridia":
        return [(n, os.path.join(raw, n)) for n in sorted(x for x in os.listdir(raw) if x.startswith("record_"))]
    if f == "lithuania":
        files = sorted(glob.glob(os.path.join(raw, "*_ECG.mat")), key=lambda p: int(os.path.basename(p).split("_")[0]))
        return [(os.path.basename(p)[:-8], p) for p in files]
    if f == "cinc":                                              # CinC 2017: REFERENCE-v3.csv lists every recording
        import pandas as pd
        ref = pd.read_csv(os.path.join(raw, d.get("reference", "REFERENCE-v3.csv")), header=None, names=["rec", "lab"])
        out = []
        for n in ref.rec:
            p = os.path.join(raw, n + ".mat")
            if os.path.exists(p) and os.path.getsize(p) > 0:
                out.append((n, raw))
        return out
    raise ValueError(f"unknown fmt {f!r}")


def _rdann(path, exts):
    import wfdb
    for e in exts:
        try:
            return wfdb.rdann(path, e)
        except Exception:
            continue
    raise FileNotFoundError(f"{path}: none of {exts}")


def load_wfdb(d, name, folder):
    import wfdb
    path = os.path.join(folder, name)
    sig, fields = wfdb.rdsamp(path, channels=[d.get("lead", 0)])
    atr = wfdb.rdann(path, "atr")
    marks = []
    for s, a in zip(atr.sample, atr.aux_note if atr.aux_note is not None else [""] * len(atr.sample)):
        a = (a or "").replace("\x00", "").strip()
        if a.startswith("("):
            marks.append((int(s), a))
    marks.sort()
    if d.get("beat_ext", "qrs") == "atr" and d.get("all_atr_beats"):   # every .atr entry, as the paper's NSRDB converter
        beats = np.asarray(atr.sample, dtype=np.int64)
    elif d.get("beat_ext", "qrs") == "atr":
        beats = np.array([s for s, sym in zip(atr.sample, atr.symbol) if sym in BEAT_SYMS], dtype=np.int64)
    else:
        beats = np.asarray(_rdann(path, ["qrs", "qrsc"]).sample, dtype=np.int64)
    beats = np.unique(beats)
    af_labels = tuple(d.get("af_labels", ["(AFIB", "(AFL"]))
    if marks:
        ms = np.array([m[0] for m in marks]); mc = np.array([m[1].startswith(af_labels) for m in marks])
        pos = np.searchsorted(ms, beats, side="right") - 1
        af = np.where(pos >= 0, mc[np.clip(pos, 0, None)], False)
        first = int(ms[0])
    else:
        af = np.zeros(len(beats), bool); first = 0
    r = dict(sig=sig[:, 0], fs=float(fields["fs"]), ref_beats=beats, ref_af=af.astype(np.uint8), first_mark=first, mode="beats")
    if d.get("metadata") and os.path.exists(d["metadata"]):                 # patient ids, e.g. VitalDB cases -> subjects
        import pandas as pd
        M = pd.read_csv(d["metadata"], dtype=str); r["group"] = dict(zip(M.record_id, M.patient_id)).get(name, name)
    return r


def load_sph(d, name, raw):
    import pandas as pd
    from scipy.io import loadmat
    S = loadmat(os.path.join(raw, name + ".mat"))
    m = np.asarray(S[[k for k in S if not k.startswith("__")][0]], dtype=np.float64)
    if m.ndim == 2:
        m = m.T if m.shape[0] < m.shape[1] else m
        m = m[:, min(d.get("lead", 0), m.shape[1] - 1)]
    sig = m.ravel() / d.get("gain", 1.0)
    csv = f"label{name[len('afdata'):]}.csv" if d.get("csv_rule") == "sph" else ("label0.csv" if name == "afdata0" else name + ".csv")
    T = pd.read_csv(os.path.join(raw, csv)); cols = {c.lower(): c for c in T.columns}
    tc = next(v for k, v in cols.items() if "time" in k); sc = next(v for k, v in cols.items() if "symbol" in k)
    fs = float(d["fs"]); b = np.floor(T[tc].values.astype(np.float64) * fs / 1000 + 0.5).astype(np.int64)   # MATLAB round(t*Fs/1000)
    af = (T[sc].astype(str).values == "Af")
    o = np.argsort(b)
    return dict(sig=sig, fs=fs, ref_beats=b[o], ref_af=af[o].astype(np.uint8), first_mark=0, mode="beats")


def load_iridia(d, name, folder):
    import h5py, pandas as pd
    parts, lens = [], []
    for f in sorted(glob.glob(os.path.join(folder, "*_ecg_[0-9]*.h5"))):
        with h5py.File(f, "r") as h:
            a = h[list(h.keys())[0]][:]
        if a.ndim == 2:
            a = a.T if a.shape[0] < a.shape[1] else a
            a = a[:, d.get("lead", 0)]
        parts.append(a.astype(np.float32)); lens.append(len(a))
    off = np.concatenate([[0], np.cumsum(lens)])
    lab = pd.read_csv(glob.glob(os.path.join(folder, "*_ecg_labels.csv"))[0])
    st = off[lab.start_file_index.values.astype(int)] + lab.start_qrs_index.values
    en = off[lab.end_file_index.values.astype(int)] + lab.end_qrs_index.values
    group = name
    if d.get("metadata") and os.path.exists(d["metadata"]):
        M = pd.read_csv(d["metadata"], dtype=str); g = dict(zip(M.record_id, M.patient_id)); group = g.get(name, name)
    return dict(sig=np.concatenate(parts), fs=float(d.get("fs", 200)), ref_beats=np.zeros(0, np.int64), ref_af=np.zeros(0, np.uint8),
                first_mark=0, af_start=st.astype(np.int64), af_end=en.astype(np.int64), mode="intervals", group=group)


def load_lithuania(d, name, path):
    import h5py
    with h5py.File(path, "r") as h:
        e = h["ECG"]; ax = int(np.argmax(e.shape)); a = e[:, 0] if ax == 0 else e[0, :]
        x = a.astype(np.float32); del a; x /= np.float32(d.get("gain", 1000.0))        # = astype(float32) / gain, in place
        gt = np.asarray(h["QRSindex"]).ravel().astype(np.int64) - 1
        af = np.asarray(h["AF_annotation"]).ravel()
    gt = gt[(gt >= 0) & (gt < len(x))]
    if len(af) == len(gt) - 1:
        af = np.r_[af, af[-1]]
    elif len(af) != len(gt):
        af = np.zeros(len(gt))
    flag = np.isin(af, [1, 4]).astype(np.uint8)
    return dict(sig=x, fs=float(d.get("fs", 500)), ref_beats=gt, ref_af=flag, first_mark=0, mode="beats")


def load_cinc(d, name, raw):
    """CinC 2017 single-lead AliveCor strip (300 Hz). The whole recording is AF if its reference label is 'A'; the noisy
    class '~' and 'Other rhythm' count as non-AF. Stored as one AF interval so windows take the recording label."""
    import pandas as pd
    from scipy.io import loadmat
    ref = pd.read_csv(os.path.join(raw, d.get("reference", "REFERENCE-v3.csv")), header=None, names=["rec", "lab"]).set_index("rec").lab
    x = loadmat(os.path.join(raw, name + ".mat"))["val"][0].astype(np.float64) / d.get("gain", 1000.0)
    is_af = ref.get(name) == "A"
    return dict(sig=x, fs=float(d.get("fs", 300)), ref_beats=np.zeros(0, np.int64), ref_af=np.zeros(0, np.uint8), first_mark=0,
                af_start=np.array([0] if is_af else [], np.int64), af_end=np.array([len(x)] if is_af else [], np.int64),
                mode="intervals", group=str(ref.get(name, "?")))


LOADERS = {"wfdb": load_wfdb, "sph": load_sph, "iridia": load_iridia, "lithuania": load_lithuania, "cinc": load_cinc}


def _finish(r, d):
    # same values as np.nan_to_num(np.asarray(sig, float64)) but without an extra full-length copy: convert once,
    # drop the loader's array, clean NaNs in place (copy only if the loader's array is already float64 and shared)
    s = r["sig"]; x = np.asarray(s, dtype=np.float64)
    r["sig"] = np.nan_to_num(x, copy=np.shares_memory(x, s) if isinstance(s, np.ndarray) else False); del s, x
    new = d.get("resample_to")
    if new and abs(new - r["fs"]) > 1e-9:
        from scipy.signal import resample_poly
        fr = Fraction(int(new), int(round(r["fs"])))
        r["sig"] = resample_poly(r["sig"], fr.numerator, fr.denominator)
        k = new / r["fs"]
        for key in ("ref_beats", "af_start", "af_end"):            # MATLAB: round((gt - 1) * Fs / Fs0) + 1, halves away from 0
            if key in r:
                r[key] = np.floor(np.asarray(r[key], np.float64) * k + 0.5).astype(np.int64)
        r["first_mark"] = int(np.ceil(r["first_mark"] * k)); r["fs"] = float(new)   # label_mask compares beats with the
                                                                                     # unrounded mark: beat >= m <=> beat >= ceil(m)
    r["sig"] = r["sig"].astype(np.float32)
    return r


def convert(d, name, loc):
    """One raw record -> dict(sig float32 mV at the stored rate, fs, annotations), as written to the store."""
    return _finish(LOADERS[d["fmt"]](d, name, loc), d)


def save_ann(store, name, r):
    np.savez(os.path.join(store, name + ".ann.npz"), ref_beats=r["ref_beats"], ref_af=r["ref_af"], first_mark=np.int64(r["first_mark"]),
             af_start=r.get("af_start", np.zeros(0, np.int64)), af_end=r.get("af_end", np.zeros(0, np.int64)),
             fs=np.float64(r["fs"]), mode=np.array(r["mode"]), group=np.array(r.get("group", name)), n=np.int64(len(r["sig"])))


def _ingest_one(args):
    d, name, loc, store = args
    r = convert(d, name, loc)
    np.save(os.path.join(store, name + ".sig.npy"), r["sig"])
    save_ann(store, name, r)
    return name


def keep_signals(cfg, db):
    """False: features are extracted straight from the raw files and no .sig.npy is written (saves disk and time on
    large databases); stages that need the signal (competitors, database spectra) convert again on demand."""
    return bool(cfg["databases"].get(db, {}).get("keep_signals", cfg.get("keep_signals", True)))


def n_samples(store, name):
    a = np.load(os.path.join(store, name + ".ann.npz"))
    if "n" in a.files:
        return int(a["n"])
    return int(np.load(os.path.join(store, name + ".sig.npy"), mmap_mode="r").shape[0])


def ensure_signals(cfg, db):
    """Make sure every record of db has its .sig.npy (re-converting if the database was extracted without signals)."""
    store = os.path.join(cfg["paths"]["store"], db)
    mf = os.path.join(store, "manifest.json")
    if os.path.exists(mf) and all(os.path.exists(os.path.join(store, n + ".sig.npy")) for n in manifest(cfg, db)["records"]):
        return
    ingest(cfg, [db], force=True, signals=True)


def ingest(cfg, only=None, force=False, signals=None):
    """Raw downloads -> unified store, one process per record. Databases with keep_signals: false are skipped (their
    features come straight from raw) unless signals=True (explicit `ingest` command, or a stage that needs the signal)."""
    for db, d in cfg["databases"].items():
        if only and db not in only:
            continue
        if not signals and not keep_signals(cfg, db):
            print(f"[{db}] keep_signals: false -> no store; features are extracted from the raw files", flush=True)
            continue
        raw = os.path.join(cfg["paths"]["raw"], db); store = os.path.join(cfg["paths"]["store"], db); os.makedirs(store, exist_ok=True)
        recs = list_records(d, raw)
        todo = [(d, n, loc, store) for n, loc in recs if force or not os.path.exists(os.path.join(store, n + ".ann.npz"))]
        print(f"[{db}] {len(recs)} records, {len(todo)} to convert", flush=True)
        if todo:
            with ProcessPoolExecutor(min(cfg["workers"], d.get("ingest_workers", cfg["workers"]))) as ex:
                list(ex.map(_ingest_one, todo, chunksize=1))
        write_manifest(store, [n for n, _ in recs])


def write_manifest(store, names):
    fs, hours, groups = None, 0.0, {}
    for n in names:
        a = np.load(os.path.join(store, n + ".ann.npz")); fs = float(a["fs"])
        hours += n_samples(store, n) / fs / 3600; groups[n] = str(a["group"])
    with open(os.path.join(store, "manifest.json"), "w") as f:
        json.dump(dict(records=names, fs=fs, hours=hours, groups=groups), f)


def manifest(cfg, db):
    with open(os.path.join(cfg["paths"]["store"], db, "manifest.json")) as f:
        return json.load(f)
