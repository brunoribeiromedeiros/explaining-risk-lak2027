# Frozen E-TRIALS audit: audit A1 and the real
# matrix check. This module holds the pair selection, the priority and benefit scores, and the weighted statistics;
# run_audit.py drives it. Every statistic takes a matrix of student weights (resamples x students), so the point
# estimate (all ones), the within-pair bootstrap and the dataset-wide student bootstrap share one code path.
# Models are never refitted inside a bootstrap.
import os
import zlib

import numpy as np
import pandas as pd
from scipy.special import digamma
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data', 'etrials', 'processed_experiment_data.csv')
MIN_N, MIN_ARM, FOLDS, SEED = 500, 150, 5, 42
BUDGETS = (0.10, 0.20, 0.30)
SCORES = ('risk_a', 'risk_b', 'risk_a_white', 'response')
SUPPORT = ('Answer Only', 'Hint', 'Scaffolding', 'Example', 'Explanation', 'Feedback', 'Adaptive')
CELLS = ('at-risk responsive', 'at-risk unresponsive', 'secure responsive', 'secure unresponsive')
CONTRASTS = ('responsive minus unresponsive', 'at-risk minus secure', 'within at-risk: responsive minus unresponsive',
             'secure responsive minus at-risk unresponsive')
MATRIX_MODELS = {'boosting': 'risk_a', 'linear': 'risk_a_white'}


def load():
    d = pd.read_csv(DATA)
    d['opportunity_zone'] = (d['opportunity_zone'] == 'Yes').astype(float)
    x_cols = [c for c in d.columns if c.startswith(('student_prior', 'no_student_prior', 'class_', 'no_class_prior'))]
    return d, x_cols + ['teacher_account_age_in_days', 'opportunity_zone']


def pairs(d):
    """Distinct arm pairs with at least MIN_N students and MIN_ARM per arm. A pair recorded under a second label
    or dependent measure with identical students and assignment is kept once, at its first appearance."""
    out, seen = [], set()
    for (exp, measure, pair), s in d.groupby(['experiment_id', 'dependent_measure', 'independent_measure_pair']):
        s = s.drop_duplicates('student_id').sort_values('student_id').reset_index(drop=True)
        n, n1 = len(s), int(s['condition'].sum())
        if n < MIN_N or min(n1, n - n1) < MIN_ARM:
            continue
        key = (exp, tuple(s['student_id']), tuple(s['condition']))
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(experiment=exp, measure=measure, pair=pair, support=any(k in pair for k in SUPPORT), data=s))
    return out


def hgb():
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
                                         random_state=SEED)


class WhiteBox:
    """Linear regression on median-imputed, standardised features: a fully transparent risk model."""
    def fit(self, X, y):
        self.med = np.nanmedian(X, 0)
        Z = np.where(np.isnan(X), self.med, X)
        self.mu, sd = Z.mean(0), Z.std(0)
        self.sd = np.where(sd > 0, sd, 1)
        self.m = LinearRegression().fit((Z - self.mu) / self.sd, y)
        return self

    def predict(self, X):
        return self.m.predict((np.where(np.isnan(X), self.med, X) - self.mu) / self.sd)


def aipw(X, T, Y):
    """AIPW scores with outcome models cross-fitted in FOLDS folds inside the evaluation half; the propensity is
    the treated share of the training folds, which randomization fixes up to sampling noise."""
    g = np.zeros(len(Y))
    for tr, te in KFold(FOLDS, shuffle=True, random_state=SEED).split(X):
        m0 = hgb().fit(X[tr][T[tr] == 0], Y[tr][T[tr] == 0]).predict(X[te])
        m1 = hgb().fit(X[tr][T[tr] == 1], Y[tr][T[tr] == 1]).predict(X[te])
        e = T[tr].mean()
        g[te] = m1 - m0 + T[te] * (Y[te] - m1) / e - (1 - T[te]) * (Y[te] - m0) / (1 - e)
    return g


def half_split(p, salt=0):
    """Random halves with a seed derived from the pair's identity, so adding or removing a pair changes nothing else.
    A non-zero salt draws an alternative split for the split sensitivity check."""
    seed = zlib.crc32(f"{p['experiment']}|{p['measure']}|{p['pair']}".encode() + (f'|{salt}'.encode() if salt else b''))
    return np.random.default_rng(seed).permutation(len(p['data'])) % 2


def score_pair(p, x_cols, salt=0):
    """Priority scores fitted on one half and benefit scores on the other, then the halves swap.
    Risk A: predicted outcome among control students, negated (the early warning model), boosting.
    Risk B: predicted outcome among all students ignoring condition, negated, boosting.
    Risk A white-box: Risk A with the linear model.
    Response: T-Learner, treated model minus control model, boosting."""
    s = p['data']
    X, T, Y = s[x_cols].to_numpy(float), s['condition'].to_numpy(), s['normalized_student_learning'].to_numpy()
    n, half = len(s), half_split(p, salt)
    sc = {k: np.zeros(n) for k in SCORES}
    gamma = np.zeros(n)
    for h in (0, 1):
        fit, ev = half != h, half == h
        c, t = fit & (T == 0), fit & (T == 1)
        m0 = hgb().fit(X[c], Y[c])
        sc['risk_a'][ev] = -m0.predict(X[ev])
        sc['risk_b'][ev] = -hgb().fit(X[fit], Y[fit]).predict(X[ev])
        sc['risk_a_white'][ev] = -WhiteBox().fit(X[c], Y[c]).predict(X[ev])
        sc['response'][ev] = hgb().fit(X[t], Y[t]).predict(X[ev]) - m0.predict(X[ev])
        gamma[ev] = aipw(X[ev], T[ev], Y[ev])
    # Matrix axes: median splits of predicted risk and predicted response within each evaluation half, fixed at
    # the point estimate and not recomputed in the bootstrap.
    at_risk = {m: np.zeros(n, bool) for m in MATRIX_MODELS}
    responsive = np.zeros(n, bool)
    for h in (0, 1):
        m = half == h
        responsive[m] = sc['response'][m] > np.median(sc['response'][m])
        for name, key in MATRIX_MODELS.items():
            at_risk[name][m] = sc[key][m] > np.median(sc[key][m])
    return dict(half=half, scores=sc, gamma=gamma, at_risk=at_risk, responsive=responsive, treated=T.mean(),
                student_id=s['student_id'].to_numpy())


def _harmonic(x):
    return digamma(x + 1) + np.euler_gamma


def _prefix_harmonic_sum(m):
    """Sum of H_k for k = 0 .. m-1, which equals m H_m - m."""
    return m * _harmonic(m) - m


def statistics(sp, W):
    """All pair statistics for a weight matrix W (resamples x students). A weight w counts a student w times, so a
    top-K list over the weighted sample takes the highest-priority students until the budget is used up, with the
    boundary student counted in part, which equals expanding the copies. Returns name -> array of resamples."""
    W = np.asarray(W, float)
    out = {}
    halves = [np.flatnonzero(sp['half'] == h) for h in (0, 1)]
    for key, score in sp['scores'].items():
        gains = {k: [] for k in BUDGETS}
        autoc = []
        for idx in halves:
            order = idx[np.argsort(-score[idx], kind='stable')]
            Ws, Gs = W[:, order], sp['gamma'][order]
            total = Ws.sum(1)
            mean = (Ws * Gs).sum(1) / total
            before = np.cumsum(Ws, 1) - Ws
            for k in BUDGETS:
                m = np.maximum(1, np.round(k * total))
                take = np.clip(m[:, None] - before, 0, Ws)
                gains[k].append((take * Gs).sum(1) / m - mean)
            # RATE with AUTOC weights (Yadlowsky et al., 2025): the mean over budgets q = 1..N of the top-q mean minus
            # the overall mean. A student occupying expanded positions a+1..a+w adds gamma times the sum of
            # H_N - H_(p-1) over those positions.
            coef = Ws * _harmonic(total)[:, None] - (_prefix_harmonic_sum(before + Ws) - _prefix_harmonic_sum(before))
            autoc.append((coef * Gs).sum(1) / total - mean)
        for k in BUDGETS:
            out[f'gain_{key}_{int(k * 100)}'] = np.mean(gains[k], 0)
        out[f'autoc_{key}'] = np.mean(autoc, 0)
    # Real matrix check: AIPW scores centred on their own half's weighted mean, so differences between halves and
    # experiments cannot enter a cell; contrasts are differences of centred cell means.
    centred = np.zeros_like(W)
    for idx in halves:
        centred[:, idx] = sp['gamma'][idx] - (W[:, idx] * sp['gamma'][idx]).sum(1, keepdims=True) / W[:, idx].sum(1, keepdims=True)

    def cell_mean(mask):
        w = W[:, mask]
        return (w * centred[:, mask]).sum(1) / w.sum(1)

    resp = sp['responsive']
    for name in MATRIX_MODELS:
        risk = sp['at_risk'][name]
        masks = (risk & resp, risk & ~resp, ~risk & resp, ~risk & ~resp)
        for cell, mask in zip(CELLS, masks):
            out[f'matrix_{name}_{cell}'] = cell_mean(mask)
            out[f'share_{name}_{cell}'] = W[:, mask].sum(1) / W.sum(1)
        for contrast, (a, b) in zip(CONTRASTS, ((resp, ~resp), (risk, ~risk), (masks[0], masks[1]), (masks[2], masks[1]))):
            out[f'matrix_{name}_{contrast}'] = cell_mean(a) - cell_mean(b)
    return out
