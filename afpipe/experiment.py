"""Multi-seed training, prediction and scoring shared by build_model.py and reproduce.py.

Layout under paths.results/<run_name>/:
  seedNN/model.pkl                    one trained ensemble per seed
  predictions/<db>.npz                per window: record id, start/end (s), label, raw probability and senior decision per seed
  summary.csv, per_seed.csv, per_record.csv
QRS detection and features are cached per database and detector setting (paths.cache), so a second model that uses the
same databases and detector reuses them.
"""
import copy, os, pickle, time
import numpy as np
import pandas as pd

from . import data, model, run

AF_FREE = {"nsrdb", "nstdb"}                      # databases without AF: specificity only


def seed_cfg(cfg, seed):
    c = copy.deepcopy(cfg); c["ensemble"]["seed"] = int(seed)
    c["run_name"] = os.path.join(cfg["run_name"], f"seed{int(seed):02d}")
    return c


def model_path(cfg, seed):
    return os.path.join(cfg["paths"]["results"], cfg["run_name"], f"seed{int(seed):02d}", "model.pkl")


def ensure_ingested(cfg, dbs):
    """Convert raw downloads to the unified store for any database that is not there yet."""
    todo = [db for db in dbs if not os.path.exists(os.path.join(cfg["paths"]["store"], db, "manifest.json"))]
    for db in todo:
        raw = os.path.join(cfg["paths"]["raw"], db)
        if not os.path.isdir(raw) or not os.listdir(raw):
            raise SystemExit(f"[{db}] no raw data in {raw}: run  python download.py --db {db}")
    if todo:
        data.ingest(cfg, todo)


def features(cfg, dbs):
    ensure_ingested(cfg, dbs)
    return run.extract(cfg, list(dbs))


def train_seeds(cfg, seeds, force=False, verbose=True):
    """Train (or load) one ensemble per seed on cfg['train']; returns {seed: model}."""
    out, need = {}, []
    for s in seeds:
        p = model_path(cfg, s)
        if os.path.exists(p) and not force:
            with open(p, "rb") as f:
                out[s] = pickle.load(f)
        else:
            need.append(s)
    if need:
        F = features(cfg, cfg["train"])
        X = np.concatenate([F[d]["X"] for d in cfg["train"]]); y = np.concatenate([F[d]["y"] for d in cfg["train"]])
        if verbose:
            print(f"training on {cfg['train']}: {len(y)} windows ({int(y.sum())} AF); {cfg['ensemble']['n_juniors']} juniors; seeds {need}", flush=True)
        for s in need:
            t0 = time.time(); m = model.train(X, y, seed_cfg(cfg, s)); p = model_path(cfg, s)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                pickle.dump(m, f)
            out[s] = m
            if verbose:
                print(f"  seed {s}: kept {len(m['juniors'])}/{m['n_trained']} juniors, {m['n_params']} parameters, {time.time() - t0:.0f} s", flush=True)
    return {s: out[s] for s in seeds}


def predict(cfg, models, dbs, S=None, save=True):
    """Raw probabilities and senior decisions of every seed on every window of each database.
    Returns {db: dict(D=features dict, P=(n_seeds, n) probabilities, PRED=(n_seeds, n) bool, seeds=list)}."""
    S = cfg["senior"] if S is None else S
    F = features(cfg, dbs); out = {}
    for db in dbs:
        D = F[db]; seeds = list(models)
        P = np.zeros((len(seeds), len(D["y"]))); PR = np.zeros_like(P, dtype=bool)
        for i, s in enumerate(seeds):
            P[i], PR[i] = model.predict_db(models[s], D, S)
        out[db] = dict(D=D, P=P, PRED=PR, seeds=seeds)
        if save:
            d = os.path.join(cfg["paths"]["results"], cfg["run_name"], "predictions"); os.makedirs(d, exist_ok=True)
            np.savez_compressed(os.path.join(d, f"{db}.npz"), record=D["names"][D["rid"]], t0=D["t0"], t1=D["t1"], y=D["y"],
                                seeds=np.array(seeds), proba=P.astype(np.float32), pred=PR)
    return out


def groups(cfg, db):
    return data.manifest(cfg, db).get("groups", {})


def record_counts(D, pred):
    """tp, fp, fn, tn per record for one decision vector."""
    y = D["y"] == 1; rid = D["rid"]; n = len(D["names"])
    c = np.zeros((n, 4))
    for k, m in enumerate([pred & y, pred & ~y, ~pred & y, ~pred & ~y]):
        c[:, k] = np.bincount(rid, weights=m.astype(float), minlength=n)
    return pd.DataFrame(c, columns=["tp", "fp", "fn", "tn"]).assign(record=D["names"])


def rates(tp, fp, fn, tn):
    se = 100 * tp / max(tp + fn, 1e-12); sp = 100 * tn / max(tn + fp, 1e-12); ppv = 100 * tp / max(tp + fp, 1e-12)
    return dict(se=se, sp=sp, ppv=ppv, f1=200 * tp / max(2 * tp + fp + fn, 1e-12))


def draws(cfg, n):
    """The one bootstrap of the paper: cfg eval n_boot resamples of n units (patients, or recordings where no patient id
    exists) with cfg eval seed. Drawn afresh per database, so every model and every table resamples the same patients."""
    return np.random.default_rng(cfg["eval"]["seed"]).integers(0, n, (cfg["eval"]["n_boot"], n))


def bootstrap_f1(per_unit, n_boot=2000, seed=7, metric="f1"):
    """95% CI resampling units (recordings or patients); per_unit = (n_units, 4) counts. Same draw as draws(cfg, n)."""
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(per_unit), (n_boot, len(per_unit))); c = per_unit[idx].sum(1)
    tp, fp, fn, tn = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
    v = 200 * tp / np.maximum(2 * tp + fp + fn, 1e-12) if metric == "f1" else 100 * tn / np.maximum(tn + fp, 1e-12)
    return np.percentile(v, [2.5, 97.5])


def score(cfg, preds, role=None):
    """Per-seed metrics, the mean +- SD over seeds, and the patient-level 95% CI of the seed-mean counts."""
    from sklearn.metrics import roc_auc_score
    rows, per_rec, summ = [], [], []
    for db, R in preds.items():
        D = R["D"]; y = D["y"] == 1; g = groups(cfg, db)
        C = []
        for i, s in enumerate(R["seeds"]):
            rc = record_counts(D, R["PRED"][i]); C.append(rc[["tp", "fp", "fn", "tn"]].values)
            auc = float(roc_auc_score(y, R["P"][i])) if 0 < y.sum() < len(y) else np.nan
            rows.append(dict(db=db, seed=s, **rates(*rc[["tp", "fp", "fn", "tn"]].sum().values), auc=auc))
            per_rec.append(rc.assign(db=db, seed=s))
        Cm = np.mean(C, 0); units = np.array([g.get(n, n) for n in D["names"]]); uu, inv = np.unique(units, return_inverse=True)
        per_unit = np.zeros((len(uu), 4)); np.add.at(per_unit, inv, Cm)
        metric = "sp" if db in AF_FREE or y.sum() == 0 else "f1"
        lo, hi = bootstrap_f1(per_unit, cfg["eval"]["n_boot"], cfg["eval"]["seed"], metric)
        T = pd.DataFrame([r for r in rows if r["db"] == db])
        summ.append(dict(db=db, role=role(db) if role else ("train (in-sample)" if db in cfg["train"] else "test"),
                         records=len(D["names"]), units=len(uu), windows=len(y), af_windows=int(y.sum()),
                         **{f"{k}_mean": T[k].mean() for k in ["se", "sp", "ppv", "f1", "auc"]},
                         **{f"{k}_sd": T[k].std(ddof=1) if len(T) > 1 else 0.0 for k in ["se", "sp", "ppv", "f1", "auc"]},
                         ci_metric=metric, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(summ), pd.DataFrame(rows), pd.concat(per_rec, ignore_index=True)


def write_scores(cfg, summ, per_seed, per_rec, name="summary"):
    d = os.path.join(cfg["paths"]["results"], cfg["run_name"]); os.makedirs(d, exist_ok=True)
    summ.to_csv(os.path.join(d, f"{name}.csv"), index=False); per_seed.to_csv(os.path.join(d, "per_seed.csv"), index=False)
    per_rec.to_csv(os.path.join(d, "per_record.csv"), index=False)
    return d


def print_summary(summ):
    pd.set_option("display.width", 220)
    show = summ.assign(**{"F1 (mean+-SD)": [f"{m:.2f} +- {s:.2f}" for m, s in zip(summ.f1_mean, summ.f1_sd)],
                          "Sp (mean+-SD)": [f"{m:.2f} +- {s:.2f}" for m, s in zip(summ.sp_mean, summ.sp_sd)],
                          "95% CI": [f"{a:.2f}-{b:.2f} ({m})" for a, b, m in zip(summ.ci_lo, summ.ci_hi, summ.ci_metric)]})
    print(show[["db", "role", "records", "windows", "af_windows", "F1 (mean+-SD)", "Sp (mean+-SD)", "se_mean", "ppv_mean", "auc_mean", "95% CI"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
