"""Noise tempering in the senior stage and the 10 Hz noise estimate. Run:  python tests/test_temper.py

1. temper: null gives the same decisions as before the option existed (no guard column at all).
2. The compiled senior stage and the Python one (senior_record) agree with tempering on.
3. With alpha 0, a noisy stretch inside an AF episode stays AF and a noisy stretch inside sinus rhythm stays non-AF,
   where the untempered model calls the noisy sinus stretch AF.
4. The noise estimate reads clean min-max streams as clean and falls as noise is added.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afpipe import model as M, noise
from afpipe.data import DEFAULTS


def records(rng, n_rec=6, n=200):
    P, G, R = [], [], []
    for r in range(n_rec):
        af = np.zeros(n, bool); af[60:140] = r % 2 == 0
        p = np.where(af, rng.uniform(0.6, 0.95, n), rng.uniform(0.02, 0.3, n))
        g = rng.uniform(12, 30, n); g[90:100] = rng.uniform(-6, 2, 10); g[20:30] = rng.uniform(-6, 2, 10)
        p[20:30] = rng.uniform(0.7, 0.95, 10)                                 # noise looks like AF in sinus rhythm
        P.append(p); G.append(g); R.append(np.full(n, r))
    return np.concatenate(P), np.concatenate(G), np.concatenate(R)


def main():
    rng = np.random.default_rng(3); p, g, rid = records(rng)
    t0 = np.arange(len(p)) * 50.0; t1 = t0 + 50.0                           # 64 beats in 50 s
    X20 = np.zeros((len(p), 21)); X21 = np.c_[X20, g]
    S0 = dict(DEFAULTS["senior"]); S1 = dict(S0, temper={"below_db": 3, "alpha": 0})
    a = M.predict_db(None, dict(X=X20, t0=t0, t1=t1, rid=rid), S0, p=p)[1]
    b = M.predict_db(None, dict(X=X21, t0=t0, t1=t1, rid=rid), S0, p=p)[1]
    assert (a == b).all(), "temper: null must not depend on the guard column"
    c = M.predict_db(None, dict(X=X21, t0=t0, t1=t1, rid=rid), S1, p=p)[1]
    st, en = M._edges(rid)
    d = np.concatenate([M.senior_record(p[s:e], (t1 - t0)[s:e], np.zeros(e - s), S1, 64, g[s:e]) for s, e in zip(st, en)])
    assert (c == d).all(), "compiled and Python senior stages disagree with tempering on"
    for r in range(6):
        s = st[r]
        assert not c[s + 20:s + 30].any(), "noisy sinus stretch should stay non-AF with tempering"
        if r % 2 == 0:
            assert c[s + 90:s + 100].all(), "noisy stretch inside AF should stay AF with tempering"
    assert a[st[0] + 20:st[0] + 30].any(), "test setup: without tempering the noisy sinus stretch should be called AF"
    # noise estimate on a synthetic min-max stream: clean vs noisy
    fs = 250.0; beats = np.arange(200, 200 + 130 * 200, 200, dtype=np.int64)
    si = np.sort(np.r_[beats, np.arange(0, beats[-1] + 200, 25)]).astype(np.int64); si = np.unique(si)
    base = np.where(np.isin(si, beats), 1.0, 0.0)
    G = noise.load_guard(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "guard_titen.csv"))
    est = []
    for lvl in (0.01, 0.2, 0.6):
        sv = base + lvl * rng.standard_normal(len(si))
        est.append(np.median(noise.estimate(noise.window_measures(beats, si, sv, fs, 64), G)))
    assert est[0] > est[1] > est[2], f"noise estimate should fall as noise grows: {est}"
    print("test_temper: all checks passed", [round(float(e), 1) for e in est])


if __name__ == "__main__":
    main()
