"""v2.1 against v1 and the four released networks on the two unseen databases (VitalDB, MIMIC-III AF), rebuilt from
their public sources. Run after:

    python download.py --db vitaldb mimicaf                                   # the two databases (afpipe/unseen.py)
    python reproduce.py                                                        # v1: results/paper/seedNN/model.pkl
    python -m afpipe.competitors -c configs/unseen.yaml --db vitaldb mimicaf   # ArNetECG, ArNet2 (TensorFlow environment)
    python tools/pytorch_competitors/run_all.py --config configs/unseen.yaml --db vitaldb mimicaf [--torch-python ...]
    (add --db mitdb to both network steps for the level-2 rows: each network's threshold re-chosen on MITDB)
    python -m v2.compare_unseen --update-table                                 # this script; then python -m v2.figure

Rules, the same for every model: it runs on the whole recording, and only labelled windows lying wholly inside the
annotated interval (data/raw/<db>/intervals.csv) are scored. v2.1 and v1 use 64-beat windows labelled by
afpipe.sig.window_labels; each network uses its own native windows, labelled by afpipe.competitors.window_labels, and
its released decision. F1 is pooled over windows; v1 is the mean F1 of its 10 seeds. Intervals and paired differences
(v2.1 minus model) resample patients (2,000 resamples, the same draws for every model).
Writes results/unseen/counts.csv (per recording and model) and results/unseen/comparison.csv."""
import argparse, glob, multiprocessing, os, pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from afpipe import data, model, noise, run, sig

DBS = ("vitaldb", "mimicaf")
NETS = {"ArNetECG": "ArNetECG", "ArNet2": "ArNet2", "ECGFounder": "ECGFounder", "Net1D": "HongNet1D"}
_G = {}


def _counts(p, y):
    return np.array([(p & y).sum(), (p & ~y).sum(), (~p & y).sum(), (~p & ~y).sum()], np.int64)


def _init(cfg, seeds, dbs):
    sig.init_worker(cfg)
    ms = []
    for f in seeds:
        with open(f, "rb") as fh:
            ms.append(pickle.load(fh))
    iv = {db: pd.read_csv(cfg["databases"][db]["intervals"], dtype={"record": str}).set_index("record") for db in dbs}
    _G.update(cfg=cfg, models=ms, iv=iv)


def _record(task):
    """v2.1 and every v1 seed on one whole recording: counts over the labelled windows inside the interval."""
    from v2 import pipeline as D, core
    db, name, loc = task; cfg = _G["cfg"]; S = cfg["senior"]; nb = cfg["windows"]["beats"]
    r = data.convert(cfg["databases"][db], name, loc); x = r.pop("sig"); fs = float(r["fs"]); grp = str(r.get("group", name))
    out = dict(db=db, record=name, group=grp)
    if name not in _G["iv"][db].index:
        return out, {}
    s0, s1 = _G["iv"][db].loc[name, ["start_s", "end_s"]]
    res = {}
    # v2.1
    b, si, sv = D.stream(x, fs); nw = sig.n_windows(b, 64); y = sig.window_labels(b, nw, 64, r)
    keep = (y[:nw] >= 0) & (b[0:nw * 64:64] / fs >= s0) & (b[64:nw * 64 + 1:64] / fs <= s1)
    if keep.any():
        res["v2.1"] = _counts(core.predict_record(b, si, sv, fs)["pred"][keep], y[:nw][keep] == 1)
    # v1: the paper's detector, features and per-recording stage on every window of the recording
    b, si, sv = sig.detect_record(x, fs, cfg["sparse"], sig._G["det"]); del x
    nw = sig.n_windows(b, nb); y = sig.window_labels(b, nw, nb, r)
    X = sig.window_features(b, si, sv, fs, nb, cfg["windows"]["noise_mv"])
    g = noise.estimate(noise.window_measures(np.asarray(b, np.int64), np.asarray(si, np.int64), np.asarray(sv, np.float64), fs, nb),
                       sig._G.get("guard"))
    X = np.c_[X, g].astype(np.float32); t0 = b[0:nw * nb:nb] / fs; t1 = b[nb:nw * nb + 1:nb] / fs
    keep = (y >= 0) & (t0 >= s0) & (t1 <= s1)
    if keep.any() and nw:
        Dr = dict(X=X, t0=t0, t1=t1, rid=np.zeros(nw, np.int32))
        for k, m in enumerate(_G["models"], 1):
            _, pred = model.predict_db(m, Dr, S, nbeat=nb)
            res[f"v1 seed {k:02d}"] = _counts(pred[keep], y[keep] == 1)
    return out, res


def mitdb_thresholds(cfg, grid=np.round(np.arange(0.01, 1.0, 0.01), 2)):
    """Level 2: each network's decision threshold re-chosen on MITDB (best window F1 over a 0.01 grid), if its MITDB
    outputs exist (python -m afpipe.competitors -c configs/unseen.yaml --db mitdb, and run_all.py --db mitdb)."""
    f = os.path.join(cfg["paths"]["results"], "competitors", "mitdb.csv.gz")
    if not os.path.exists(f):
        return {}
    T = pd.read_csv(f); T = T[T.label >= 0]; thr = {}
    for nice, name in NETS.items():
        d = T[T.model == name]
        if len(d):
            y = d.label.values == 1; q = d.proba.values
            thr[nice] = float(grid[int(np.argmax([f1(_counts(q >= t, y)) for t in grid]))])
    return thr


def network_counts(cfg, db, groups, thr=None):
    f = os.path.join(cfg["paths"]["results"], "competitors", f"{db}.csv.gz")
    T = pd.read_csv(f, dtype={"record": str}); iv = pd.read_csv(cfg["databases"][db]["intervals"], dtype={"record": str}).set_index("record")
    T = T[(T.label >= 0) & T.record.isin(iv.index)]
    T = T[(T.t_start.values >= iv.loc[T.record, "start_s"].values) & (T.t_end.values <= iv.loc[T.record, "end_s"].values)]
    rows = []
    for nice, name in NETS.items():
        d = T[T.model == name]
        if not len(d):
            print(f"[{db}] no {nice} rows in {f}", flush=True); continue
        for rec, g in d.groupby("record"):
            c = _counts(g.pred.values == 1, g.label.values == 1)
            rows.append(dict(db=db, record=rec, group=groups.get(rec, rec), model=nice, tp=c[0], fp=c[1], fn=c[2], tn=c[3]))
            if thr and nice in thr:
                c = _counts(g.proba.values >= thr[nice], g.label.values == 1)
                rows.append(dict(db=db, record=rec, group=groups.get(rec, rec), model=nice + " (MITDB threshold)", tp=c[0], fp=c[1], fn=c[2], tn=c[3]))
    return rows


def f1(c):
    return 200 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--config", default=os.path.join(ROOT, "configs", "unseen.yaml"))
    ap.add_argument("--v1", default=None, help="v1 models (default <results>/paper/seed*/model.pkl)")
    ap.add_argument("--workers", type=int, default=0); ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--db", nargs="*", default=list(DBS), choices=DBS)
    ap.add_argument("--update-table", nargs="?", const=os.path.join(ROOT, "v2", "comparison.csv"), default=None,
                    help="also write the unseen columns of v2/comparison.csv (both databases only)")
    a = ap.parse_args(argv); dbs = tuple(a.db); tag = "" if set(dbs) == set(DBS) else "_" + "_".join(dbs); cfg = data.load_config(a.config); out = os.path.join(cfg["paths"]["results"], "unseen")
    os.makedirs(out, exist_ok=True); nwk = a.workers or max(1, (os.cpu_count() or 2) - 1)
    seeds = sorted(glob.glob(a.v1 or os.path.join(cfg["paths"]["results"], "paper", "seed*", "model.pkl")))
    if len(seeds) != 10:
        sys.exit(f"expected the 10 v1 seed models, found {len(seeds)}: run `python reproduce.py` first (or pass --v1)")
    tasks = []
    for db in dbs:
        recs = data.list_records(cfg["databases"][db], os.path.join(cfg["paths"]["raw"], db))
        tasks += [(run._raw_size(loc, n), (db, n, loc)) for n, loc in recs]
    tasks.sort(key=lambda t: t[0], reverse=True); t0 = time.time(); rows = []; groups = {db: {} for db in dbs}
    print(f"{len(tasks)} recordings, {nwk} workers", flush=True)
    with ProcessPoolExecutor(nwk, mp_context=multiprocessing.get_context("spawn"), initializer=_init, initargs=(cfg, seeds, dbs)) as ex:
        for meta, res in ex.map(_record, [t for _, t in tasks], chunksize=1):
            rows += [dict(meta, model=k, tp=c[0], fp=c[1], fn=c[2], tn=c[3]) for k, c in res.items()]
            groups[meta["db"]][meta["record"]] = meta["group"]
    print(f"v2.1 and v1: {time.time() - t0:.0f} s", flush=True)
    C = pd.DataFrame(rows); thr = mitdb_thresholds(cfg)
    if thr:
        print("MITDB thresholds: " + ", ".join(f"{k} {v:.2f}" for k, v in thr.items()), flush=True)
    for db in dbs:                                                             # patient of every recording, scored or not
        C = pd.concat([C, pd.DataFrame(network_counts(cfg, db, groups[db], thr))], ignore_index=True)
    C.to_csv(os.path.join(out, f"counts{tag}.csv"), index=False)

    res = []
    for db in dbs:
        d = C[C.db == db]; d = d[d[["tp", "fp", "fn", "tn"]].sum(axis=1) > 0]                # recordings with scored windows
        grp = sorted(d.group.unique()); gi = {g: i for i, g in enumerate(grp)}
        lv2 = [f"{m} (MITDB threshold)" for m in NETS if f"{m} (MITDB threshold)" in set(d.model)]
        models = ["v2.1"] + [f"v1 seed {k:02d}" for k in range(1, 11)] + list(NETS) + lv2
        A = np.zeros((len(models), len(grp), 4), np.int64)                    # model x patient x (tp, fp, fn, tn)
        for i, m in enumerate(models):
            for _, r in d[d.model == m].iterrows():
                A[i, gi[r.group]] += [r.tp, r.fp, r.fn, r.tn]
        B = np.random.default_rng(1).integers(0, len(grp), (a.boot, len(grp)))
        P = f1(A.sum(1)); Pb = np.stack([f1(A[:, b].sum(1)) for b in B])         # (boot, model)
        v1, v1b = P[1:11].mean(), Pb[:, 1:11].mean(1)
        est = {"v2.1": (P[0], Pb[:, 0]), "v1 (paper)": (v1, v1b), **{m: (P[11 + j], Pb[:, 11 + j]) for j, m in enumerate(list(NETS) + lv2)}}
        for m, (v, vb) in est.items():
            dlt = est["v2.1"][0] - v; db_ = est["v2.1"][1] - vb
            res.append(dict(db=db, model=m, f1=round(v, 2), lo=round(np.percentile(vb, 2.5), 2), hi=round(np.percentile(vb, 97.5), 2),
                            v21_minus=None if m == "v2.1" else round(dlt, 2),
                            v21_minus_lo=None if m == "v2.1" else round(np.percentile(db_, 2.5), 2),
                            v21_minus_hi=None if m == "v2.1" else round(np.percentile(db_, 97.5), 2),
                            windows=int(d[d.model == ("v1 seed 01" if m == "v1 (paper)" else m)][["tp", "fp", "fn", "tn"]].values.sum()),
                            patients=len(grp)))
        print(f"[{db}] v1 seeds: " + " ".join(f"{v:.2f}" for v in P[1:11]), flush=True)
    R = pd.DataFrame(res); R.to_csv(os.path.join(out, f"comparison{tag}.csv"), index=False)
    pd.set_option("display.width", 200); print("\n" + R.to_string(index=False))
    if a.update_table and not tag:
        update_table(R, a.update_table); print(f"\nupdated {a.update_table}; redraw the figure with python -m v2.figure")


def update_table(R, path):
    """Write the unseen-database columns of v2/comparison.csv (the table behind the model card and the figure)."""
    T = pd.read_csv(path, dtype=str); col = {"vitaldb": "VitalDB", "mimicaf": "MIMIC-III"}
    for _, r in R.iterrows():
        m = r.model.replace(" (MITDB threshold)", ""); row = T.model == m
        if not row.any():
            continue
        if r.model.endswith("(MITDB threshold)"):
            T.loc[row, f"{col[r.db]}, MITDB threshold (level 2)"] = f"{r.f1:.2f}"
            continue
        T.loc[row, col[r.db]] = f"{r.f1:.2f} [{r.lo:.2f}, {r.hi:.2f}]"
        if m != "v2.1":
            T.loc[row, f"{col[r.db]}: v2.1 minus model"] = f"{r.v21_minus:+.2f} [{r.v21_minus_lo:+.2f}, {r.v21_minus_hi:+.2f}]"
    T.to_csv(path, index=False)


if __name__ == "__main__":
    main()
