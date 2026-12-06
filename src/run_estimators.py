# Study E (after submission): how the trial size needed for targeting by response depends on the estimator. The same
# worlds and the same simulated trials as study T, with the T-learners of run_matrix.py and four further estimators of
# the response: the X-learner, the DR-learner, the R-learner and a causal forest. Each estimator is fitted within the
# two outer folds of study T, so a trial student is ranked by a model that never saw their outcome and every other
# student by the mean of the two fold models; the X-, DR- and R-learners cross-fit their nuisance models over two inner
# folds of the outer training fold. The probability of support is known to be one half, as in the trial. The T-learner
# rows must reproduce t_trial_size.csv and m_worlds.csv exactly. Frozen outputs are read, never written. Run from the
# repository root:
#   uv run python src/run_estimators.py [--worlds N] [--pilot] [--resume]
# --resume keeps the anchor and pattern blocks already in e_estimators.csv and runs only the rest.
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchors as A  # noqa: E402
import worlds as W  # noqa: E402
import run_matrix as M  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'outputs')
SIZES = (357, 1000, 3000, 10000, 'all')
ESTIMATORS = ('t-logit', 't-boost', 'x-boost', 'dr-boost', 'r-boost', 'causal-forest')
E = 0.5  # probability of support in the trial


def draw_trial(n, seed, size):
    """The trial of study M when size is 'all' and of study T otherwise, drawn with the same generators."""
    if size == 'all':
        rng = np.random.default_rng([seed, 6])
        return np.arange(n), (rng.random(n) < 0.5).astype(int)
    rng = np.random.default_rng([seed, 7, size])
    idx = np.sort(rng.choice(n, size=size, replace=False))
    return idx, (rng.random(size) < 0.5).astype(int)


def regressor():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                                         random_state=M.SEED)


def _fit_reg(X, z):
    m = regressor().fit(X, z)
    return m.predict


def _inner(t):
    """Two inner folds of an outer training fold, stratified by assignment."""
    return list(StratifiedKFold(2, shuffle=True, random_state=M.SEED).split(np.zeros(len(t)), t))


def _impute(Xtr):
    """Median imputation with missing indicators for the causal forest, which does not accept missing values."""
    med, miss = Xtr.median(), [c for c in Xtr.columns if Xtr[c].isna().any()]

    def f(X):
        Z = X.fillna(med)
        for c in miss:
            Z[f'{c}__missing'] = X[c].isna().astype(float)
        return Z.to_numpy(float)
    return f


def fit_estimator(name, X, t, y):
    """Fit one estimator of the response on trial students X, assignment t and outcome y; return a predictor."""
    if name in ('t-boost', 't-logit'):
        make = M.black_box if name == 't-boost' else M.WhiteBox
        p = {a: M._fit_pass(make, X[t == a], y[t == a]) for a in (0, 1)}
        return lambda Xn: p[1](Xn) - p[0](Xn)
    if name == 'causal-forest':
        from econml.grf import CausalForest
        f = _impute(X)
        cf = CausalForest(n_estimators=200, min_samples_leaf=20, max_samples=0.45, honest=True, inference=False,
                          n_jobs=1, random_state=M.SEED).fit(f(X), t, y)
        return lambda Xn: cf.predict(f(Xn)).ravel()
    # Out-of-fold nuisance predictions over the inner folds.
    n = len(X)
    mu0, mu1, mm = np.zeros(n), np.zeros(n), np.zeros(n)
    for a, b in _inner(t):
        Xa, ta, ya = X.iloc[a], t[a], y[a]
        if name in ('x-boost', 'dr-boost'):
            mu0[b] = M._fit_pass(M.black_box, Xa[ta == 0], ya[ta == 0])(X.iloc[b])
            mu1[b] = M._fit_pass(M.black_box, Xa[ta == 1], ya[ta == 1])(X.iloc[b])
        else:
            mm[b] = M._fit_pass(M.black_box, Xa, ya)(X.iloc[b])
    if name == 'x-boost':
        d1, d0 = y - mu0, mu1 - y
        f1, f0 = _fit_reg(X[t == 1], d1[t == 1]), _fit_reg(X[t == 0], d0[t == 0])
        return lambda Xn: E * f0(Xn) + (1 - E) * f1(Xn)
    if name == 'dr-boost':
        phi = mu1 - mu0 + t * (y - mu1) / E - (1 - t) * (y - mu0) / (1 - E)
        return _fit_reg(X, phi)
    # R-learner: with a known constant propensity its weighted loss is a regression of (y - m) / (t - e) on X.
    return _fit_reg(X, (y - mm) / (t - E))


def estimate(X, types, seed, size):
    n = len(X)
    idx, t = draw_trial(n, seed, size)
    y1 = np.isin(types[idx], (0, 2)).astype(int)
    y0 = np.isin(types[idx], (2, 3)).astype(int)
    y = np.where(t == 1, y1, y0)
    rest = np.setdiff1d(np.arange(n), idx)
    tau = {e: np.zeros(n) for e in ESTIMATORS}
    for tr, te in StratifiedKFold(2, shuffle=True, random_state=M.SEED).split(idx, t):
        for e in ESTIMATORS:
            f = fit_estimator(e, X.iloc[idx[tr]], t[tr], y[tr])
            tau[e][idx[te]] = f(X.iloc[idx[te]])
            if len(rest):
                tau[e][rest] += 0.5 * f(X.iloc[rest])
    return tau


def world_chunk(ctx, fi, fam, ws, sizes):
    ai, anchor = ctx['ai'], ctx['anchor']
    n, k = len(anchor.X), ctx['k']
    rows = []
    for w in ws:
        world = W.draw(ai, fi, w, ctx['Z'], anchor.moderators, anchor.y0, ctx['ach_col'], anchor.achievement_sign)
        types, seed = world.types, W.world_seed(ai, fi, w)
        n_pers = int((types == 0).sum())
        for size in sizes:
            t0 = time.time()
            tau = estimate(anchor.X, types, seed, size)
            secs = time.time() - t0
            for e in ESTIMATORS:
                _, gain, capture = M.list_metrics(types, M.top_k(tau[e], k), n_pers)
                rows.append(dict(anchor=anchor.name, family=fam, world=w, trial=n if size == 'all' else size,
                                 estimator=e, net_gain=gain, capture=capture,
                                 rho=stats.spearmanr(tau[e], world.u).statistic, seconds_all=secs))
    return rows


def run(n_worlds, pilot, resume=False):
    out = os.path.join(OUT, 'pilot') if pilot else OUT
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, 'e_estimators.csv')
    rows, done = [], set()
    if resume and os.path.exists(path):
        prev = pd.read_csv(path)
        rows = prev.to_dict('records')
        done = set(zip(prev.anchor, prev.family))
        print(f'resuming: {len(done)} anchor and pattern blocks already done', flush=True)
    for ai, loader in enumerate(A.ANCHORS):
        anchor = loader()
        n = len(anchor.X)
        sizes = ('all',) if ai == 0 else SIZES
        Z = W.standardise(anchor.X[anchor.moderators].to_numpy())
        ctx = dict(ai=ai, anchor=anchor, Z=Z, ach_col=anchor.moderators.index(anchor.achievement), k=int(round(0.2 * n)))
        for fi, fam in enumerate(W.FAMILIES):
            if (anchor.name, fam) in done:
                continue
            t0 = time.time()
            chunks = [[w] for w in range(n_worlds)]
            for chunk_rows in Parallel(n_jobs=M.N_JOBS)(delayed(world_chunk)(ctx, fi, fam, c, sizes) for c in chunks):
                rows.extend(chunk_rows)
            print(f'{anchor.name} {fam}: {n_worlds} worlds at trial sizes {sizes}, {time.time() - t0:.0f} s', flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
    verify(pd.DataFrame(rows))


def verify(r):
    """The T-learner rows must equal study T at the four trial sizes and study M with the full trial."""
    t = r[r.estimator.isin(('t-boost', 't-logit'))]
    st = pd.read_csv(os.path.join(OUT, 't_trial_size.csv'))
    m = pd.read_csv(os.path.join(OUT, 'm_worlds.csv'))
    st, m = st[st.budget == 'K=20%'], m[m.budget == 'K=20%']
    bad, checked = [], 0
    for e, col in (('t-boost', 'response-t-boost'), ('t-logit', 'response-t-logit')):
        te = t[t.estimator == e]
        key = ['anchor', 'family', 'world', 'trial']
        j = te.merge(st[key + [f'{col}_net_gain', f'{col}_capture']], on=key)
        full = te.merge(m[['anchor', 'family', 'world', f'{col}_net_gain', f'{col}_capture']], on=['anchor', 'family', 'world'])
        full = full[full.trial == full.anchor.map(te.groupby('anchor').trial.max())]
        for d in (j, full):
            checked += len(d)
            for a, b in (('net_gain', f'{col}_net_gain'), ('capture', f'{col}_capture')):
                if not np.allclose(d[a], d[b], atol=1e-12):
                    bad.append(f'{e} {a}')
    print(f'Reproduction check: {checked} T-learner rows against t_trial_size.csv and m_worlds.csv, mismatches: {bad or "none"}')
    assert not bad, 'the T-learner rows do not reproduce studies T and M'


if __name__ == '__main__':
    args = sys.argv[1:]
    nw = int(args[args.index('--worlds') + 1]) if '--worlds' in args else 100
    run(2 if '--pilot' in args else nw, '--pilot' in args, '--resume' in args)
