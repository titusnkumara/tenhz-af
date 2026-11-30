"""Sparse logistic ensemble ("juniors"), pruning and weighting, per-recording senior stage, evaluation.

Ported from the MATLAB run (train_juniors / prune_and_weight / apply_senior): each junior is an L1 logistic regression on a
random bag of 8-12 of the 20 features and a small balanced random draw of training windows; lambda chosen as MATLAB's
lassoglm does (100-value geometric path from lambda_max down to 1e-4 * lambda_max, random 10-fold CV, population-SD
standardisation inside each fit, Index1SE rule), then the fitclinear-equivalent light-L1 refit (lambda = 1/N) on the
surviving features. Checked against a MATLAB R2024b trace of the paper training (tools/trace_matlab_training.m). The senior stage shifts each recording's
probabilities so that the density valley between its outermost peaks maps to 0.5, smooths with a two-state HMM and applies
the lead-off and noise overrides last.
"""
import numpy as np
from joblib import Parallel, delayed
from scipy.signal import find_peaks
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .sig import GUARD_COL, MORPH, NCLF, NOISE_COL, RHYTHM

try:
    from numba import njit
except ImportError:
    njit = lambda f: f

def _sk_version():
    import sklearn
    return tuple(int(x) for x in sklearn.__version__.split(".")[:2])


_L1 = {"l1_ratio": 1.0} if _sk_version() >= (1, 8) else {"penalty": "l1"}   # scikit-learn 1.8 deprecates penalty=


def _lr(C):
    """L1-penalised logistic regression (liblinear). random_state is fixed because liblinear's coordinate descent shuffles
    the data; without it two runs of the same seed differ slightly (coefficients by up to ~0.04)."""
    return LogisticRegression(C=C, solver="liblinear", intercept_scaling=100.0, random_state=0, **_L1)


def _fit_pop(Xs, y, C):
    """lassoglm standardises inside every fit with the population SD."""
    mu, sd = Xs.mean(0), Xs.std(0); sd[sd == 0] = 1
    return _lr(C).fit((Xs - mu) / sd, y), mu, sd


def _lassoglm_support(Xs, y, cv, rng):
    """Active set at lassoglm's Index1SE: lambda path of 100 values from lambda_max = max|X'(y - mean y)|/N down to
    1e-4 * lambda_max; random (unstratified) K folds as cvpartition; objective (1/N) Deviance + lambda*|b|_1, i.e.
    liblinear C = 1/(N lambda); fold deviance scaled to N; largest lambda whose CV deviance is within one SE of the minimum."""
    N = len(y); mu, sd = Xs.mean(0), Xs.std(0); sd[sd == 0] = 1
    lmax = np.max(np.abs(((Xs - mu) / sd).T @ (y - y.mean()))) / N
    lam = lmax * np.logspace(-4, 0, 100)
    fold = np.empty(N, int); fold[rng.permutation(N)] = np.arange(N) % cv
    D = np.zeros((cv, len(lam)))
    for q in range(cv):
        a, b = fold != q, fold == q
        for i, L in enumerate(lam):
            m, mm, ss = _fit_pop(Xs[a], y[a], 1.0 / (a.sum() * L))
            p = np.clip(m.predict_proba((Xs[b] - mm) / ss)[:, 1], 1e-12, 1 - 1e-12)
            D[q, i] = -2 * np.sum(y[b] * np.log(p) + (1 - y[b]) * np.log(1 - p)) * N / b.sum()
    md, se = D.mean(0), D.std(0, ddof=1) / np.sqrt(cv); im = int(np.argmin(md))
    i1 = int(np.flatnonzero(md <= md[im] + se[im]).max())
    c = _fit_pop(Xs, y, 1.0 / (N * lam[i1]))[0].coef_[0]
    act = np.flatnonzero(np.abs(c) > 1e-6)
    return act if len(act) else np.array([int(np.abs(c).argmax())])


def _junior(it, X, y, E):
    if E.get("seed_scheme", "independent") == "paper":
        rng = np.random.default_rng(it * 100 + E["seed"])          # paper scheme: seeds of different seedBase overlap
    else:
        rng = np.random.default_rng([E["seed"], it])               # independent stream per (seed, junior)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    nA, nN = min(len(pos), E["max_af"]), min(len(neg), E["max_nonaf"])
    if nA == 0:
        nN = min(len(neg), E["nonaf_if_no_af"])
    sel = np.concatenate([rng.choice(pos, nA, replace=False), rng.choice(neg, nN, replace=False)]); rng.shuffle(sel)
    nT = int(round((1 - E["val_frac"]) * len(sel))); tr, va = sel[:nT], sel[nT:]
    feat = np.sort(rng.choice(NCLF, int(rng.integers(E["bag"][0], E["bag"][1] + 1)), replace=False))
    Xt = X[tr][:, feat]; mu = Xt.mean(0); sg = Xt.std(0, ddof=1); sg[sg == 0] = 1
    Xts, Xvs = (Xt - mu) / sg, (X[va][:, feat] - mu) / sg; ytr = y[tr].astype(int)
    act = _lassoglm_support(Xts, ytr, E["cv"], rng)
    m = _lr(1.0).fit(Xts[:, act], ytr)                                # fitclinear lasso (lambda = 1/N) refit on the support
    sv = Xvs[:, act] @ m.coef_[0] + m.intercept_[0]; ctr = sv.mean(); pv = sv - ctr > 0; yv = y[va] == 1
    gm = np.sqrt((pv & yv).sum() / max(yv.sum(), 1) * (~pv & ~yv).sum() / max((~yv).sum(), 1))
    return dict(feat=feat[act], coef=m.coef_[0], bias=float(m.intercept_[0]), mu=mu[act], sigma=sg[act], center=float(ctr), gmean=float(gm))


def train(X, y, cfg):
    """Train n_juniors in parallel, tag by dominant family, prune within each family, weight by G-mean."""
    E = cfg["ensemble"]
    js = Parallel(n_jobs=cfg["workers"])(delayed(_junior)(it, X[:, :NCLF], y, E) for it in range(1, E["n_juniors"] + 1))
    g = np.array([j["gmean"] for j in js]); tags = []
    for j in js:
        nr, nm = np.isin(j["feat"], RHYTHM).sum(), np.isin(j["feat"], MORPH).sum()
        tags.append("R" if nr > nm else ("M" if nm > nr else "H"))
    keep = np.zeros(len(js), bool); tags = np.array(tags)
    for t in "RMH":
        ix = np.flatnonzero(tags == t)
        if len(ix):
            k = g[ix] >= g[ix].mean() - (g[ix].std(ddof=1) if len(ix) > 1 else 0)
            if not k.any():
                k[g[ix].argmax()] = True
            keep[ix[k]] = True
    kept = [j for j, k in zip(js, keep) if k]; w = g[keep] / g[keep].sum()
    n_par = sum(len(j["coef"]) for j in kept) + 2 * len(kept)
    return dict(juniors=kept, w=w, tags=tags[keep], n_trained=len(js), n_params=int(n_par))


def junior_probs(model, X):
    """(n_juniors, n) probability of each junior (exp overflow for very negative logits gives exactly 0)."""
    Q = np.empty((len(model["juniors"]), len(X)))
    with np.errstate(over="ignore"):
        for i, j in enumerate(model["juniors"]):
            z = ((X[:, j["feat"]] - j["mu"]) / j["sigma"]) @ j["coef"] + j["bias"] - j["center"]
            Q[i] = 1.0 / (1.0 + np.exp(-z))
    return Q


def ensemble_prob(model, X):
    p = np.zeros(len(X))
    with np.errstate(over="ignore"):
        for j, w in zip(model["juniors"], model["w"]):
            z = ((X[:, j["feat"]] - j["mu"]) / j["sigma"]) @ j["coef"] + j["bias"] - j["center"]
            p += w / (1.0 + np.exp(-z))
    return p


# ----------------------------------------------------------------------------------------------- senior
@njit(cache=True)
def _viterbi(l0, l1, a00, a01, a10, a11):
    T = len(l0); b0 = np.zeros(T, np.bool_); b1 = np.zeros(T, np.bool_)
    d0 = np.log(0.5) + l0[0]; d1 = np.log(0.5) + l1[0]
    for t in range(1, T):
        x = d0 + a00; z = d1 + a10
        if z > x:
            n0 = z; b0[t] = True
        else:
            n0 = x
        x = d0 + a01; z = d1 + a11
        if z > x:
            n1 = z; b1[t] = True
        else:
            n1 = x
        d0 = n0 + l0[t]; d1 = n1 + l1[t]
    s = np.zeros(T, np.bool_); k = d1 > d0; s[T - 1] = k
    for t in range(T - 2, -1, -1):
        k = b1[t + 1] if k else b0[t + 1]; s[t] = k
    return s


def viterbi2(p, p0, p1):
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return _viterbi(np.log(1 - p), np.log(p), np.log(p0), np.log(1 - p0), np.log(1 - p1), np.log(p1)) if len(p) else np.zeros(0, bool)


def kde_valley(p, h, prom, peaks=False):
    """Threshold at the density minimum between the outermost KDE peaks (None if fewer than two peaks).
    With peaks=True also return the positions of those two peaks."""
    xi = np.linspace(p.min() - 3 * h, p.max() + 3 * h, 100)
    f = np.exp(-0.5 * ((xi[:, None] - p[None, :]) / h) ** 2).sum(1) / (len(p) * h * np.sqrt(2 * np.pi))
    pk, _ = find_peaks(f, prominence=prom * f.max())
    th = None if len(pk) < 2 else float(xi[pk[0] + np.argmin(f[pk[0]:pk[-1] + 1])])
    return (th, (float(xi[pk[0]]), float(xi[pk[-1]])) if th is not None else None) if peaks else th


def recalibrate(p, S):
    """Per-recording recalibration: shift the logits so the density valley maps to 0.5. S['recal']: 'valley' (paper),
    'one_side' (only when both outer peaks lie on the same side of 0.5) or 'off'."""
    mode = S.get("recal", "valley")
    if mode == "off" or not S["adaptive"] or len(p) <= S["min_windows"]:
        return p
    th, pk = kde_valley(p, S["kde_width"], S["peak_prom"], peaks=True)
    if th is None or (mode == "one_side" and (pk[0] - 0.5) * (pk[1] - 0.5) <= 0):
        return p
    q = np.clip(p, 1e-6, 1 - 1e-6); t = np.clip(th, 1e-3, 1 - 1e-3)
    return 1 / (1 + np.exp(-(np.log(q / (1 - q)) - np.log(t / (1 - t)))))


def overrides(pred, dur, noise, S, nbeat=64):
    pred[(dur < nbeat * 60 / S["hr"][1]) | (dur > nbeat * 60 / S["hr"][0]) | (noise > S["noise_thresh"])] = False
    return pred


def _temper_cfg(S):
    """S['temper'] = {'below_db': x, 'alpha': a} or None: windows whose noise estimate is below x dB have their
    (recalibrated) logit multiplied by a before the HMM, so a = 0 leaves their state to the neighbouring windows."""
    T = S.get("temper")
    return (False, 0.0, 1.0) if not T else (True, float(T["below_db"]), float(T["alpha"]))


def temper(p, guard, S):
    on, thr, al = _temper_cfg(S)
    if not on or guard is None:
        return p
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return np.where(guard < thr, 1 / (1 + np.exp(-al * np.log(q / (1 - q)))), p)


def senior_record(p, dur, noise, S, nbeat=64, guard=None):
    """p: ensemble probabilities of one recording in time order; dur: window durations (s); noise: feature 21;
    guard: noise estimate in dB (column GUARD_COL). Recalibration, noise tempering (S['temper']), two-state HMM
    (S['smooth'] False: threshold 0.5 instead), then the heart-rate and noise overrides."""
    p = temper(recalibrate(p, S), guard, S)
    pred = viterbi2(p, S["hmm"][0], S["hmm"][1]) if S.get("smooth", True) else p > 0.5
    return overrides(pred, dur, noise, S, nbeat)


# Compiled senior stage: identical decisions to senior_record (kde_valley with scipy's peak prominence), one call per database.
@njit(cache=True)
def _prominence(f, i):
    """scipy.signal.peak_prominences for the peak at i: height above the higher of the two bases, each base the minimum
    between the peak and the nearest strictly higher sample (or the edge) on that side."""
    lmin = f[i]; k = i
    while k > 0:
        k -= 1
        if f[k] > f[i]:
            break
        if f[k] < lmin:
            lmin = f[k]
    rmin = f[i]; k = i
    while k < len(f) - 1:
        k += 1
        if f[k] > f[i]:
            break
        if f[k] < rmin:
            rmin = f[k]
    return f[i] - max(lmin, rmin)


@njit(cache=True)
def _kde_valley_nb(p, h, prom):
    """Returns (threshold, found). Same grid, density and peak rule as kde_valley (scipy find_peaks: local maxima incl.
    flat tops taken at their middle, with prominence >= prom * max density)."""
    n = len(p); lo = p.min() - 3 * h; hi = p.max() + 3 * h; G = 100
    xi = np.empty(G); f = np.zeros(G); c = n * h * np.sqrt(2 * np.pi); step = (hi - lo) / (G - 1)
    for g in range(G):
        xi[g] = g * step + lo
    xi[G - 1] = hi
    for g in range(G):
        s = 0.0
        for t in range(n):
            u = (xi[g] - p[t]) / h; s += np.exp(-0.5 * u * u)
        f[g] = s / c
    fmax = f.max(); first = -1; last = -1; i = 1
    while i < G - 1:
        if f[i - 1] < f[i]:
            j = i
            while j + 1 < G - 1 and f[j + 1] == f[i]:
                j += 1
            if f[j + 1] < f[i]:
                mid = (i + j) // 2
                if _prominence(f, mid) >= prom * fmax:
                    if first < 0:
                        first = mid
                    last = mid
                i = j + 1
                continue
        i += 1
    if first < 0 or last == first:
        return 0.5, False
    b = first
    for g in range(first, last + 1):
        if f[g] < f[b]:
            b = g
    return xi[b], True


@njit(cache=True)
def _senior_all(p, starts, ends, dur, noise, adaptive, min_windows, h, prom, smooth, p0, p1, dmin, dmax, nthr,
                guard, tempered, tthr, talpha):
    pred = np.zeros(len(p), np.bool_)
    for r in range(len(starts)):
        a = starts[r]; b = ends[r]; q = p[a:b].copy()
        if adaptive and (b - a) > min_windows:
            th, ok = _kde_valley_nb(q, h, prom)
            if ok:
                t = min(max(th, 1e-3), 1 - 1e-3); lt = np.log(t / (1 - t))
                for k in range(len(q)):
                    v = min(max(q[k], 1e-6), 1 - 1e-6); q[k] = 1 / (1 + np.exp(-(np.log(v / (1 - v)) - lt)))
        if tempered:
            for k in range(len(q)):
                if guard[a + k] < tthr:
                    v = min(max(q[k], 1e-6), 1 - 1e-6); q[k] = 1 / (1 + np.exp(-talpha * np.log(v / (1 - v))))
        if smooth:
            for k in range(len(q)):
                q[k] = min(max(q[k], 1e-10), 1 - 1e-10)
            s = _viterbi(np.log(1 - q), np.log(q), np.log(p0), np.log(1 - p0), np.log(1 - p1), np.log(p1))
        else:
            s = q > 0.5
        for k in range(len(q)):
            d = dur[a + k]
            pred[a + k] = s[k] and not (d < dmin or d > dmax or noise[a + k] > nthr)
    return pred


def _edges(rid):
    _, first = np.unique(rid, return_index=True); st = np.sort(first)
    return st.astype(np.int64), np.r_[st[1:], len(rid)].astype(np.int64)


def predict_db(model, D, S, p=None, nbeat=64):
    """Senior stage per recording (compiled). S['smooth_across'] True runs one HMM over the whole database (ablation);
    S['recal'] 'one_side' uses the Python path."""
    p = ensemble_prob(model, D["X"]) if p is None else p
    dur = D["t1"] - D["t0"]; nz = D["X"][:, NOISE_COL]; st, en = _edges(D["rid"])
    tempered, tthr, talpha = _temper_cfg(S)
    if tempered and D["X"].shape[1] <= GUARD_COL:
        raise ValueError("senior.temper needs the noise estimate column; re-extract features with this version of afpipe")
    gd = D["X"][:, GUARD_COL] if D["X"].shape[1] > GUARD_COL else np.full(len(p), 30.0)
    if S.get("smooth_across") or S.get("recal", "valley") == "one_side":
        if S.get("smooth_across"):
            q = np.concatenate([temper(recalibrate(p[a:b], S), gd[a:b], S) for a, b in zip(st, en)])
            return p, overrides(viterbi2(q, S["hmm"][0], S["hmm"][1]), dur, nz, S)
        pred = np.zeros(len(p), bool)
        for a, b in zip(st, en):
            pred[a:b] = senior_record(p[a:b], dur[a:b], nz[a:b], S, nbeat, gd[a:b])
        return p, pred
    adaptive = bool(S["adaptive"]) and S.get("recal", "valley") != "off"
    pred = _senior_all(np.ascontiguousarray(p, np.float64), st, en, np.ascontiguousarray(dur, np.float64), np.ascontiguousarray(nz, np.float64),
                       adaptive, int(S["min_windows"]), float(S["kde_width"]), float(S["peak_prom"]), bool(S.get("smooth", True)),
                       float(S["hmm"][0]), float(S["hmm"][1]), nbeat * 60 / S["hr"][1], nbeat * 60 / S["hr"][0], float(S["noise_thresh"]),
                       np.ascontiguousarray(gd, np.float64), tempered, tthr, talpha)
    return p, pred


# ----------------------------------------------------------------------------------------------- evaluation
def _rates(c):
    tp, fp, fn, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    return (100 * tp / np.maximum(tp + fn, 1), 100 * tn / np.maximum(tn + fp, 1), 100 * tp / np.maximum(tp + fp, 1),
            200 * tp / np.maximum(2 * tp + fp + fn, 1))


def evaluate(D, p, pred, groups, n_boot, seed):
    """Pooled window metrics, record- (or patient-) level bootstrap CI of F1, AUC of the raw probability."""
    y = D["y"] == 1; rid = D["rid"]; ur = np.unique(rid)
    cnt = np.array([[(pred & y)[rid == r].sum(), (pred & ~y)[rid == r].sum(), (~pred & y)[rid == r].sum(), (~pred & ~y)[rid == r].sum()] for r in ur], float)
    units = np.array([groups.get(D["names"][r], D["names"][r]) for r in ur]); uu, inv = np.unique(units, return_inverse=True)
    per = np.zeros((len(uu), 4)); np.add.at(per, inv, cnt)
    sens, spec, prec, f1 = (float(v) for v in _rates(cnt.sum(0)))
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(uu), (n_boot, len(uu)))
    lo, hi = np.percentile(_rates(per[idx].sum(1))[3], [2.5, 97.5])
    auc = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    return dict(windows=len(y), records=len(ur), af_share=100 * float(y.mean()), sens=sens, spec=spec, prec=prec, f1=f1, f1_lo=float(lo), f1_hi=float(hi), auc=auc)
