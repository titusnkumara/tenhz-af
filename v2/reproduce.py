"""Reproduce the v2 results table from the raw databases (downloaded with download.py):

    python -m v2.reproduce [--config configs/paper.yaml] [--raw <raw dir>] [db ...]      (default: all databases below)

Each record goes raw ECG -> TiTen beats + 10 Hz stream (v2.pipeline.stream) -> 64-beat windows with reference labels
(afpipe.sig.window_labels) -> v2.core.predict_record on the labelled windows (the convention of the development tables).
Prints F1 (specificity for NSRDB/NSTDB) with a patient-resampled 95% interval, and the frozen value it must match."""
import argparse, multiprocessing, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from afpipe import data, run, sig

EXPECTED = dict(afdb=97.54, ltaf=98.13, shdb=88.92, sph=99.79, sphdb=92.72, iridia=97.16, lithuania=91.47,
                cinc2017=82.09, nsrdb=99.81, nstdb=100.00)                    # frozen model, 2 Dec 2026 (Sp for nsrdb, nstdb)
SP_ONLY = ("nsrdb", "nstdb")
_G = {}


def _init(cfg, sems):
    _G.update(cfg=cfg, sems=sems)


def _work(task):
    from v2 import pipeline as D, core
    db, name, loc = task; cfg = _G["cfg"]; sem = _G["sems"].get(db)
    if sem is not None:
        sem.acquire()
    try:
        r = data.convert(cfg["databases"][db], name, loc)
    finally:
        if sem is not None:
            sem.release()
    x = r.pop("sig"); fs = float(r["fs"]); beats, si, sv = D.stream(x, fs); del x
    nw = sig.n_windows(beats, 64); y = sig.window_labels(beats, nw, 64, r); keep = y[:nw] >= 0
    grp = str(r.get("group", name)) if db != "cinc2017" else name               # CinC 2017: resample recordings
    if keep.sum() == 0:
        return db, grp, np.zeros(4, np.int64)
    p = core.predict_record(beats, si, sv, fs, keep=keep)["pred"]; yy = y[:nw][keep] == 1
    return db, grp, np.array([(p & yy).sum(), (p & ~yy).sum(), (~p & yy).sum(), (~p & ~yy).sum()], np.int64)


def _metric(c, sp):
    tp, fp, fn, tn = c
    return 100 * tn / max(tn + fp, 1) if sp else 200 * tp / max(2 * tp + fp + fn, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("dbs", nargs="*", default=list(EXPECTED))
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "paper.yaml")); ap.add_argument("--raw")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv); cfg = data.load_config(a.config); raw = a.raw or cfg["paths"]["raw"]
    ctx = multiprocessing.get_context("spawn"); tasks, sems = [], {}; nwk = a.workers or max(1, (os.cpu_count() or 2) - 1)
    for db in a.dbs:
        d = cfg["databases"][db]; recs = data.list_records(d, os.path.join(raw, db))
        sems[db] = ctx.Semaphore(max(1, min(nwk, d.get("ingest_workers", nwk))))
        tasks += [(run._raw_size(loc, n), (db, n, loc)) for n, loc in recs]
    tasks.sort(key=lambda t: t[0], reverse=True); t0 = time.time(); out = {db: {} for db in a.dbs}
    print(f"{len(tasks)} records, {nwk} workers", flush=True)
    with ProcessPoolExecutor(nwk, mp_context=ctx, initializer=_init, initargs=(cfg, sems)) as ex:
        for db, grp, c in ex.map(_work, [t for _, t in tasks], chunksize=1):
            out[db][grp] = out[db].get(grp, 0) + c
    print(f"done in {time.time() - t0:.0f} s\n\n{'database':10s} {'metric':6s} {'v2':>7s} {'95% CI':>17s} {'frozen':>7s}  match")
    ok = True
    for db in a.dbs:
        sp = db in SP_ONLY; G = np.array(list(out[db].values())); v = _metric(G.sum(0), sp)
        rng = np.random.default_rng(1); bs = [_metric(G[i].sum(0), sp) for i in rng.integers(0, len(G), (2000, len(G)))]
        m = abs(v - EXPECTED[db]) < 0.005; ok &= m
        print(f"{db:10s} {'Sp' if sp else 'F1':6s} {v:7.2f} [{np.percentile(bs, 2.5):6.2f}, {np.percentile(bs, 97.5):6.2f}] {EXPECTED[db]:7.2f}  {'yes' if m else 'NO'}")
    af = [db for db in a.dbs if db not in SP_ONLY and db != "cinc2017"]
    if len(af) == 7:
        print(f"\nmean F1 over the 7 AF databases: {np.mean([_metric(np.array(list(out[d].values())).sum(0), False) for d in af]):.2f} (frozen 95.10)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
