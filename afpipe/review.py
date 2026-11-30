"""Simulated human review: a reviewer confirms the rhythm of a few windows ("strips") of a recording, and those
confirmations choose the recording's operating point.

Candidate operating points of a recording: the automatic decision of the senior stage, and the decisions obtained by
moving the recording's threshold to theta (logits shifted so that theta maps to 0.5, then the same HMM and overrides) for
theta in 0.5, the density valleys at bandwidth 0.05 and 0.025, 0.05..0.95 in steps of 0.05, 0.99 and 0.999.
The reviewer's strips select the candidate with the fewest disagreements; ties go to the automatic decision, otherwise to
the candidate whose threshold is closest to the automatic one, so a review moves a threshold only when the strips
contradict it.  Confirmed strips stay in the scoring with the model's post-review decision (they are not forced to the
reviewer's label and not removed), so every reported F1 is over all labelled windows.

Strip choice:   random  - k windows drawn at random from the recording
                uncertain - the k windows whose raw probability is closest to the automatic threshold
                bands   - one window from each of k equal-width bands of the recording's probability range
Recording choice: all recordings; the least confident q% (mean |recalibrated p - 0.5| lowest first); or the recordings the
                  model flags as containing AF (predicted burden >= 1%), as a clinician does before signing a report.
A reviewer with accuracy < 1 flips each confirmed label independently with probability 1 - accuracy.
"""
import numpy as np
import pandas as pd

from . import model as M
from .sig import GUARD_COL, NOISE_COL

GRID = [0.5] + [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)] + [0.99, 0.999]


def _shift(p, th):
    q = np.clip(p, 1e-6, 1 - 1e-6); t = np.clip(th, 1e-3, 1 - 1e-3)
    return 1 / (1 + np.exp(-(np.log(q / (1 - q)) - np.log(t / (1 - t)))))


def _auto_threshold(p, S):
    if not S["adaptive"] or S.get("recal", "valley") == "off" or len(p) <= S["min_windows"]:
        return 0.5
    th = M.kde_valley(p, S["kde_width"], S["peak_prom"])
    return 0.5 if th is None else th


def candidates(p, auto_pred, dur, noise, S, guard=None):
    """(thresholds, decisions[n_cand, n]) for one recording; row 0 is the automatic decision."""
    a = _auto_threshold(p, S); ths = list(GRID)
    for h in (0.05, 0.025):
        v = M.kde_valley(p, h, S["peak_prom"]) if len(p) > 3 else None
        if v is not None:
            ths.append(float(v))
    ths = sorted(set(round(t, 4) for t in ths), key=lambda t: abs(t - a))      # nearest to the automatic threshold first
    dec = [auto_pred.copy()]
    for t in ths:
        q = M.temper(_shift(p, t), guard, S)
        pr = M.viterbi2(q, S["hmm"][0], S["hmm"][1]) if S.get("smooth", True) else q > 0.5
        dec.append(M.overrides(pr, dur, noise, S))
    return np.array([a] + ths), np.array(dec)


def prepare(R, S, seed_index):
    """Candidates of every recording of one database for one seed."""
    D = R["D"]; p = R["P"][seed_index]; auto = R["PRED"][seed_index]; dur = D["t1"] - D["t0"]; nz = D["X"][:, NOISE_COL]
    gd = D["X"][:, GUARD_COL] if D["X"].shape[1] > GUARD_COL else None
    _, first = np.unique(D["rid"], return_index=True); edges = list(np.sort(first)) + [len(p)]; out = []
    for a, b in zip(edges[:-1], edges[1:]):
        th, dec = candidates(p[a:b], auto[a:b], dur[a:b], nz[a:b], S, None if gd is None else gd[a:b])
        q = M.recalibrate(p[a:b], S)
        out.append(dict(a=a, b=b, p=p[a:b], y=D["y"][a:b] == 1, th=th, dec=dec, auto=auto[a:b],
                        conf=float(np.abs(q - 0.5).mean()), burden=float(auto[a:b].mean())))
    return out


def _strips(r, k, how, rng):
    n = len(r["p"]); k = min(k, n)
    if how == "random":
        return rng.choice(n, k, replace=False)
    if how == "uncertain":
        return np.argsort(np.abs(r["p"] - r["th"][0]))[:k]
    lo, hi = r["p"].min(), r["p"].max(); edges = np.linspace(lo, hi + 1e-12, k + 1); pick = []
    for i in range(k):                                                      # bands
        m = np.flatnonzero((r["p"] >= edges[i]) & (r["p"] < edges[i + 1]))
        m = np.setdiff1d(m, pick)
        pick.append(int(rng.choice(m)) if len(m) else int(rng.choice(np.setdiff1d(np.arange(n), pick))))
    return np.array(pick)


def review_choice(r, k, how, rng, accuracy=1.0):
    """Index of the candidate chosen after the recording's strips are confirmed (0 = automatic)."""
    if k <= 0:
        return 0
    s = _strips(r, k, how, rng); lab = r["y"][s].copy()
    if accuracy < 1:
        lab ^= rng.random(len(s)) > accuracy
    return int(np.argmin((r["dec"][:, s] != lab[None, :]).sum(1)))     # first minimum: automatic, then nearest threshold


def _cand_counts(r):
    y = r["y"][None, :]; d = r["dec"]
    return np.stack([(d & y).sum(1), (d & ~y).sum(1), (~d & y).sum(1), (~d & ~y).sum(1)], 1).astype(float)   # (n_cand, 4)


def select(recs, policy, q, rng):
    """Indices of recordings to review."""
    n = len(recs)
    if policy == "all":
        return np.arange(n)
    if policy == "flagged":
        return np.array([i for i, r in enumerate(recs) if r["burden"] >= 0.01], int)
    m = int(np.ceil(q / 100 * n)) if q > 0 else 0
    if policy == "least_confident":
        return np.argsort([r["conf"] for r in recs], kind="stable")[:m]
    return rng.choice(n, m, replace=False)                                  # random recordings


def _run_seed(R, S, settings, draws, i, seed):
    rng = np.random.default_rng([seed, i]); recs = prepare(R, S, i)
    C = [_cand_counts(r) for r in recs]; n = np.array([len(r["y"]) for r in recs], float)
    ref = np.array([r["y"].mean() for r in recs]); best = np.array([int(np.argmin(c[:, 1] + c[:, 2])) for c in C])
    rows = []
    for st in settings:
        nd = 1 if (st["k"] == 0 or st.get("oracle") or st["how"] == "uncertain") else draws
        for d in range(nd):
            sel = select(recs, st["policy"], st.get("q", 100), rng); idx = np.zeros(len(recs), int)
            for j in sel:
                idx[j] = best[j] if st.get("oracle") else review_choice(recs[j], st["k"], st["how"], rng, st.get("accuracy", 1.0))
            cnt = np.array([C[j][idx[j]] for j in range(len(recs))]); tp, fp, fn, tn = cnt.sum(0); bur = (cnt[:, 0] + cnt[:, 1]) / n
            rows.append(dict(setting=st["name"], seed=R["seeds"][i], draw=d, f1=200 * tp / max(2 * tp + fp + fn, 1), reviewed=len(sel),
                             recordings=len(recs), strips=len(sel) * st["k"], burden_mae=float(100 * np.abs(bur - ref).mean()),
                             nonaf_cleared=int(((ref < 0.04) & (bur < 0.04)).sum()), nonaf=int((ref < 0.04).sum()),
                             af_found=int(((ref >= 0.04) & (bur >= 0.04)).sum()), af=int((ref >= 0.04).sum())))
    return rows


def run_db(R, S, settings, draws=20, seed=0, workers=1):
    """settings: list of dict(name, k, how, policy, q, accuracy, oracle). One row per (setting, seed, draw): F1 over all
    labelled windows, burden error (pp) per recording, AF / non-AF recordings found and cleared (burden >= 4% = AF)."""
    from joblib import Parallel, delayed
    out = Parallel(n_jobs=min(workers, len(R["seeds"])))(delayed(_run_seed)(R, S, settings, draws, i, seed) for i in range(len(R["seeds"])))
    return pd.DataFrame([r for rows in out for r in rows])


def default_settings():
    S = [dict(name="automatic", k=0, how="random", policy="all")]
    for k in (1, 3, 5, 10, 20):
        S.append(dict(name=f"random k={k}", k=k, how="random", policy="all"))
        S.append(dict(name=f"uncertain k={k}", k=k, how="uncertain", policy="all"))
    for q in (10, 20, 30, 50):
        S.append(dict(name=f"least confident {q}%, k=5", k=5, how="random", policy="least_confident", q=q))
        S.append(dict(name=f"random recordings {q}%, k=5", k=5, how="random", policy="random", q=q))
    S.append(dict(name="flagged, k=10 bands", k=10, how="bands", policy="flagged"))
    S.append(dict(name="flagged, k=10 bands, 90% reviewer", k=10, how="bands", policy="flagged", accuracy=0.9))
    S.append(dict(name="oracle threshold per recording", k=0, how="random", policy="all", oracle=True))
    return S


def run(preds, S, dbs, draws=20, seed=0, workers=1):
    out = []
    for db in dbs:
        if db in preds:
            out.append(run_db(preds[db], S, default_settings(), draws, seed, workers).assign(db=db))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
