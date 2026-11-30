"""Orchestration and command line:  python -m afpipe {download,ingest,extract,train,test,run} -c config.yaml"""
import argparse, glob, hashlib, json, multiprocessing, os, pickle, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from . import data, model, sig


def _key(cfg):
    d = cfg["detector"]
    from . import tenhz
    from . import noise
    gp = noise.guard_path(cfg); gh = hashlib.md5(open(gp, "rb").read()).hexdigest() if os.path.exists(gp) else "none"
    s = json.dumps([cfg["sparse"], cfg["windows"], cfg["detectors"][d], d, sig.VERSION, tenhz.__version__, gh], sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:8]


def _cache_file(cfg, db):
    return os.path.join(cfg["paths"]["cache"], cfg["detector"], f"{db}.{_key(cfg)}.npz")


def check_guard(cfg):
    """senior.temper needs noise-estimate coefficients for the configured detector."""
    from . import noise
    if cfg["senior"].get("temper") and not os.path.exists(noise.guard_path(cfg)):
        raise SystemExit(f"senior.temper is on but {noise.guard_path(cfg)} does not exist; fit it with "
                         f"python tools/train_guard.py --detector {cfg['detector']} (or set senior.temper: null)")


def _raw_size(loc, name):
    """Size of a record's raw files (largest first scheduling)."""
    if os.path.isfile(loc):
        return os.path.getsize(loc)
    fs = glob.glob(os.path.join(loc, name + "*")) or (glob.glob(os.path.join(loc, "*")) if os.path.basename(loc) == name else [])
    return sum(os.path.getsize(f) for f in fs if os.path.isfile(f))


def extract(cfg, dbs, force=False):
    """Detect + features for every record of every database, one process per record; cached per database and detector."""
    check_guard(cfg)
    out, todo = {}, []
    for db in dbs:
        f = _cache_file(cfg, db)
        if os.path.exists(f) and not force:
            z = np.load(f); out[db] = {k: z[k] for k in z.files}
        else:
            todo.append(db)
    if todo:
        tasks, direct, sems = [], {}, {}
        ctx = multiprocessing.get_context("spawn")
        for db in todo:
            st = os.path.join(cfg["paths"]["store"], db)
            recs = data.manifest(cfg, db)["records"] if os.path.exists(os.path.join(st, "manifest.json")) else None
            if recs and all(os.path.exists(os.path.join(st, r + ".sig.npy")) for r in recs):      # from the store
                tasks += [(os.path.getsize(os.path.join(st, r + ".sig.npy")), (db, r)) for r in recs]
            else:                                                       # no signals stored -> straight from raw
                d = cfg["databases"][db]; recs = data.list_records(d, os.path.join(cfg["paths"]["raw"], db)); os.makedirs(st, exist_ok=True)
                direct[db] = [n for n, _ in recs]
                sems[db] = ctx.Semaphore(max(1, min(cfg["workers"], d.get("ingest_workers", cfg["workers"]))))
                tasks += [(_raw_size(loc, n), (db, n, loc)) for n, loc in recs]
        tasks.sort(key=lambda t: t[0], reverse=True)                     # biggest first: better load balance
        t0 = time.time()
        with ProcessPoolExecutor(cfg["workers"], mp_context=ctx, initializer=sig.init_worker, initargs=(cfg, sems)) as ex:
            res = list(ex.map(sig.process_record, [t for _, t in tasks], chunksize=1))
        for db, names in direct.items():
            data.write_manifest(os.path.join(cfg["paths"]["store"], db), names)
        for db in todo:
            rs = sorted((r for r in res if r["db"] == db), key=lambda r: r["name"]); names = [r["name"] for r in rs]
            D = dict(X=np.concatenate([r["X"] for r in rs]), y=np.concatenate([r["y"] for r in rs]),
                     t0=np.concatenate([r["t0"] for r in rs]), t1=np.concatenate([r["t1"] for r in rs]),
                     rid=np.concatenate([np.full(len(r["y"]), i, np.int32) for i, r in enumerate(rs)]), names=np.array(names))
            os.makedirs(os.path.dirname(_cache_file(cfg, db)), exist_ok=True); np.savez(_cache_file(cfg, db), **D); out[db] = D
            print(f"[{db}] {len(names)} records, {len(D['y'])} labelled windows, {sum(r['n_unlab'] for r in rs)} unlabelled dropped", flush=True)
        print(f"extraction: {time.time() - t0:.0f} s with {cfg['workers']} workers", flush=True)
    return out


def _model_path(cfg):
    return os.path.join(cfg["paths"]["results"], cfg["run_name"], "model.pkl")


def cmd_train(cfg, force=False):
    F = extract(cfg, cfg["train"], force)
    X = np.concatenate([F[d]["X"] for d in cfg["train"]]); y = np.concatenate([F[d]["y"] for d in cfg["train"]])
    print(f"training on {cfg['train']}: {len(y)} windows, {int(y.sum())} AF; {cfg['ensemble']['n_juniors']} juniors", flush=True)
    t0 = time.time(); m = model.train(X, y, cfg)
    os.makedirs(os.path.dirname(_model_path(cfg)), exist_ok=True)
    with open(_model_path(cfg), "wb") as f:
        pickle.dump(m, f)
    print(f"kept {len(m['juniors'])}/{m['n_trained']} juniors ({m['n_params']} learned parameters) in {time.time() - t0:.0f} s -> {_model_path(cfg)}", flush=True)
    return m


def cmd_test(cfg, m=None, force=False):
    if m is None:
        with open(_model_path(cfg), "rb") as f:
            m = pickle.load(f)
    F = extract(cfg, cfg["test"], force); rows = []
    for db in cfg["test"]:
        D = F[db]; p, pred = model.predict_db(m, D, cfg["senior"])
        r = model.evaluate(D, p, pred, data.manifest(cfg, db)["groups"], cfg["eval"]["n_boot"], cfg["eval"]["seed"])
        rows.append(dict(db=db, role="train (in-sample)" if db in cfg["train"] else "test", **r))
    T = pd.DataFrame(rows); out = os.path.join(cfg["paths"]["results"], cfg["run_name"]); os.makedirs(out, exist_ok=True)
    T.to_csv(os.path.join(out, "summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n" + T.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    af = T[(T.role == "test") & (T.af_share > 0)]
    if len(af):
        print(f"\nmean F1 over {len(af)} out-of-sample databases with AF: {af.f1.mean():.2f}")
    return T


def main(argv=None):
    ap = argparse.ArgumentParser(prog="afpipe")
    ap.add_argument("cmd", choices=["download", "ingest", "extract", "train", "test", "run"])
    ap.add_argument("-c", "--config", required=True); ap.add_argument("--db", nargs="*"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv); cfg = data.load_config(a.config)
    if a.cmd == "download":
        data.download(cfg, a.db)
    elif a.cmd == "ingest":
        data.ingest(cfg, a.db, a.force, signals=True)
    elif a.cmd == "extract":
        extract(cfg, a.db or sorted(set(cfg["train"] + cfg["test"])), a.force)
    elif a.cmd == "train":
        cmd_train(cfg, a.force)
    elif a.cmd == "test":
        cmd_test(cfg, force=a.force)
    else:                                                                 # run = ingest -> extract -> train -> test
        data.ingest(cfg, a.db, a.force); cmd_test(cfg, cmd_train(cfg, a.force), a.force)
