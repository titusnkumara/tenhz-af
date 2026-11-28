"""Does more training data help?  Leave-one-database-out retraining at fixed budgets.

For each test database T, the ensemble is retrained (same recipe, same senior stage) on a patient-diverse pool drawn from
the other AF databases (T is never used): n_rec recordings drawn at random from the pooled recordings of the other AF
databases, each contributing one contiguous stretch of budget/n_rec hours at a random offset.  Budgets 6, 24 and 96 h
from 96 recordings, plus MITDB together with the 24 h pool.  The paper model (MITDB only, 24 h, 48 recordings) is the
reference.  Each configuration is trained with the same seeds; T and NSRDB are scored with the full senior stage.
"""
import copy
import numpy as np
import pandas as pd

from . import model as M

CONFIGS = [("pool 6 h", 6.0, False), ("pool 24 h", 24.0, False), ("pool 96 h", 96.0, False), ("MITDB + pool 24 h", 24.0, True)]


def draw_pool(F, sources, hours, n_rec, rng):
    """Window indices per source database: one contiguous stretch of hours/n_rec hours from each of n_rec recordings."""
    recs = [(db, r) for db in sources for r in np.unique(F[db]["rid"])]
    pick = rng.choice(len(recs), min(n_rec, len(recs)), replace=False); span = hours * 3600.0 / len(pick)
    idx = {db: [] for db in sources}
    for j in pick:
        db, r = recs[j]; D = F[db]; k = np.flatnonzero(D["rid"] == r); t0 = D["t0"][k]
        start = rng.uniform(t0.min(), max(t0.min(), t0.max() - span)); m = k[(t0 >= start) & (t0 < start + span)]
        idx[db].append(m)
    return {db: np.concatenate(v) if v else np.zeros(0, int) for db, v in idx.items()}


def _score(model, D, S):
    p, pred = M.predict_db(model, D, S); y = D["y"] == 1
    tp, fp, fn, tn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum(), (~pred & ~y).sum()
    return 200 * tp / max(2 * tp + fp + fn, 1), 100 * tn / max(tn + fp, 1)


def run(cfg, F, af_dbs, seeds, n_rec=96, log=print, tests=None):
    rows = []; S = cfg["senior"]; tr = cfg["train"]
    for T in (tests or af_dbs):
        sources = [d for d in af_dbs if d != T]
        for name, hours, with_mitdb in CONFIGS:
            for s in seeds:
                rng = np.random.default_rng(1000 * int(s) + af_dbs.index(T))
                idx = draw_pool(F, sources, hours, n_rec, rng)
                X = [F[d]["X"][i] for d, i in idx.items()]; y = [F[d]["y"][i] for d, i in idx.items()]
                if with_mitdb:
                    X += [F[d]["X"] for d in tr]; y += [F[d]["y"] for d in tr]
                X = np.concatenate(X); y = np.concatenate(y)
                c = copy.deepcopy(cfg); c["ensemble"]["seed"] = int(s)
                m = M.train(X, y, c)
                f1, _ = _score(m, F[T], S); _, sp = _score(m, F["nsrdb"], S) if "nsrdb" in F else (np.nan, np.nan)
                rows.append(dict(test=T, config=name, seed=s, f1=f1, nsrdb_sp=sp, train_windows=len(y), train_af=int(y.sum()),
                                 train_hours=hours + (sum(float((F[d]["t1"] - F[d]["t0"]).sum()) / 3600 for d in tr) if with_mitdb else 0),
                                 train_recordings=min(n_rec, sum(len(np.unique(F[d]["rid"])) for d in sources)) + (sum(len(F[d]["names"]) for d in tr) if with_mitdb else 0)))
            log(f"   datasize {T:10s} {name:18s} F1 {np.mean([r['f1'] for r in rows[-len(seeds):]]):.2f}")
    return pd.DataFrame(rows)
