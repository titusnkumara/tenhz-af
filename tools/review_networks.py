"""Simulated review applied to the four networks, as the paper applies it to the minimal detector (afpipe/review.py).

For each network and recording, the candidate operating points are the network's own decision (its released rule) and the
decisions proba >= theta for theta in the same grid as ours (0.5, 0.05..0.95 in steps of 0.05, 0.99, 0.999) plus the
density valleys of the recording's probabilities at bandwidths 0.05 and 0.025. A reviewer confirms k random windows of
the recording with their reference labels; the candidate with the fewest disagreements wins, ties going to the network's
own decision, then to the threshold nearest its own threshold. Confirmed windows stay in the scoring. F1 is pooled over
every labelled window of a database, as in Table 1. The networks have no training seeds, so each setting is drawn 200
times (the minimal detector: 10 seeds x 20 draws).

Strips are windows of each model's own grid (ArNetECG 30 s, ArNet2 60 beats, ECGFounder and Net1D 10 s), so k strips give
the networks less ECG to review than k of our 64-beat windows. The "same ECG time" settings scale k per database by the
ratio of our mean window length to the network's, so both models are given the same reviewed ECG time.

No HMM or other smoothing is added to the networks: each keeps its own decision rule, and only its threshold moves.

Usage: python tools/review_networks.py [--results results/paper] [--draws 200] [--workers 8]
Writes <results>/tables/table_S12_review_networks.csv (mean F1 per database and over the seven AF databases).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afpipe import model as M  # noqa: E402

GRID = [0.5] + [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)] + [0.99, 0.999]
AF_DBS = ["afdb", "ltaf", "shdb", "sph", "sphdb", "iridia", "lithuania"]
LABEL = {"afdb": "AFDB", "ltaf": "LTAFDB", "shdb": "SHDB-AF", "sph": "SPH", "sphdb": "SPHDB", "iridia": "IRIDIA-AF",
         "lithuania": "Lithuania"}
MODELS = {"ArNetECG": "ArNetECG", "ArNet2": "ArNet2", "ECGFounder": "ECGFounder", "HongNet1D": "Net1D"}
PEAK_PROM = 0.01                                                      # configs/paper.yaml senior.peak_prom
KS = [1, 3, 5, 10, 20]


def native_threshold(g):
    """The network's own threshold, read off its decisions: midway between the highest non-AF and lowest AF proba."""
    on = g.pred.to_numpy(bool); lo, hi = g.proba[~on].max(), g.proba[on].min()
    return float((lo + hi) / 2) if np.isfinite(lo) and np.isfinite(hi) else 0.5


def prepare(g, a):
    """Candidates of each recording: (y, decisions[n_cand, n], counts[n_cand, 3] as tp, fp, fn); row 0 = own decision."""
    out = []
    for _, r in g.groupby("record", sort=False):
        p = r.proba.to_numpy(float); y = r.label.to_numpy() == 1; auto = r.pred.to_numpy(bool)
        ths = list(GRID)
        for h in (0.05, 0.025):
            v = M.kde_valley(p, h, PEAK_PROM) if len(p) > 3 else None
            if v is not None:
                ths.append(float(v))
        ths = sorted(set(round(t, 4) for t in ths), key=lambda t: abs(t - a))
        dec = np.vstack([auto] + [p >= t for t in ths])
        cnt = np.stack([(dec & y).sum(1), (dec & ~y).sum(1), (~dec & y).sum(1)], 1)
        out.append((y, dec, cnt))
    return out


def run_one(model, db, df, k_of, draws, seed):
    g = df[(df.model == model) & (df.label >= 0)].sort_values(["record", "window"], kind="stable")
    recs = prepare(g, native_threshold(g)); rng = np.random.default_rng([seed, AF_DBS.index(db), list(MODELS).index(model)])
    best = [int(np.argmin(c[:, 1] + c[:, 2])) for _, _, c in recs]
    f1 = lambda idx: (lambda t: 200 * t[0] / max(2 * t[0] + t[1] + t[2], 1))(sum(recs[j][2][i] for j, i in enumerate(idx)))
    rows = [dict(setting="automatic", f1=f1([0] * len(recs))), dict(setting="oracle threshold per recording", f1=f1(best))]
    for name, k in k_of.items():
        vals = []
        for _ in range(draws):
            idx = []
            for y, dec, _ in recs:
                s = rng.choice(len(y), min(k, len(y)), replace=False)
                idx.append(int(np.argmin((dec[:, s] != y[s][None, :]).sum(1))))
            vals.append(f1(idx))
        rows.append(dict(setting=name, f1=float(np.mean(vals)), f1_sd=float(np.std(vals))))
    return [dict(r, model=MODELS[model], db=db) for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results/paper"); ap.add_argument("--competitors", default="results/competitors")
    ap.add_argument("--draws", type=int, default=200); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from joblib import Parallel, delayed
    jobs = []
    for db in AF_DBS:
        df = pd.read_csv(os.path.join(a.competitors, db + ".csv.gz"), dtype={"record": str})
        z = np.load(os.path.join(a.results, "predictions", db + ".npz"), allow_pickle=True)
        ours = float(np.mean((z["t1"] - z["t0"])[z["y"] >= 0]))
        for m in MODELS:
            dur = float((df.t_end - df.t_start)[(df.model == m) & (df.label >= 0)].mean())
            k_of = {f"random k={k}": k for k in KS}
            k_of.update({f"same ECG time as k={k}": max(1, int(round(k * ours / dur))) for k in (5, 10)})
            jobs.append((m, db, df[df.model == m], k_of))
    out = Parallel(n_jobs=a.workers)(delayed(run_one)(m, db, d, k, a.draws, a.seed) for m, db, d, k in jobs)
    R = pd.DataFrame([r for rows in out for r in rows])
    T = R.pivot_table(index=["model", "setting"], columns="db", values="f1").rename(columns=LABEL)
    T["mean (7 AF databases)"] = T[[LABEL[d] for d in AF_DBS]].mean(1)
    order = ["automatic"] + [f"random k={k}" for k in KS] + [f"same ECG time as k={k}" for k in (5, 10)] + ["oracle threshold per recording"]
    T = T.reindex(pd.MultiIndex.from_product([list(MODELS.values()), order])).reset_index().rename(columns={"level_0": "model", "level_1": "setting"})
    tab = os.path.join(a.results, "tables"); os.makedirs(tab, exist_ok=True)
    T.to_csv(os.path.join(tab, "table_S12_review_networks.csv"), index=False)
    R.to_csv(os.path.join(tab, "review_networks_runs.csv"), index=False)
    print(T[["model", "setting", "mean (7 AF databases)"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
