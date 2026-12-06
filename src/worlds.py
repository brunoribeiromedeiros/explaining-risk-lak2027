# Response worlds of study M. A world turns an anchor's real outcome without
# support into exact student types: persuadable, lost cause, sure thing or sleeping dog.
from dataclasses import dataclass

import numpy as np

FAMILIES = ('F1 sparse', 'F2 threshold', 'F3 informed')
TYPES = ('persuadable', 'lost cause', 'sure thing', 'sleeping dog')


def standardise(M):
    M = np.asarray(M, float)
    M = np.where(np.isnan(M), np.nanmedian(M, 0), M)
    sd = M.std(0)
    return (M - M.mean(0)) / np.where(sd > 0, sd, 1)


def world_seed(anchor_idx, family_idx, w):
    return 20270000 + 100000 * anchor_idx + 1000 * family_idx + w


@dataclass
class World:
    u: np.ndarray        # response tendency in (-1, 1)
    types: np.ndarray    # 0..3, indices into TYPES
    moderators: set      # names of the true moderators
    params: dict
    rejections: int


def _sparse(rng, Z):
    m = Z.shape[1]
    k = int(rng.integers(1, 4))
    js = rng.choice(m, size=min(k, m), replace=False)
    g = Z[:, js] @ rng.normal(0, 1, size=len(js))
    if len(js) >= 2 and rng.random() < 0.5:
        g = g + rng.normal(0, 0.7) * Z[:, js[0]] * Z[:, js[1]]
    return g, set(js.tolist())


def _threshold(rng, Z):
    k = int(rng.integers(1, 4))
    js = rng.choice(Z.shape[1], size=k, replace=True)
    g = np.zeros(len(Z))
    for j in js:
        t = np.quantile(Z[:, j], rng.uniform(0.2, 0.8))
        h = np.maximum(0, Z[:, j] - t) if rng.random() < 0.5 else np.maximum(0, t - Z[:, j])
        g += rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.5) * h
    return g, set(js.tolist())


def draw(anchor_idx, family_idx, w, Z, names, y0, ach_col, ach_sign):
    """Z: standardised moderators; names: their column names; ach_col: index of the prior achievement column in Z."""
    rng = np.random.default_rng(world_seed(anchor_idx, family_idx, w))
    rejections = 0
    while True:
        if family_idx == 0:
            g, js = _sparse(rng, Z)
            lam = None
        elif family_idx == 1:
            g, js = _threshold(rng, Z)
            lam = None
        else:
            g1, js = _sparse(rng, Z)
            lam = rng.uniform(0.3, 1.0)
            g1 = (g1 - g1.mean()) / (g1.std() + 1e-12)
            g = lam * (-ach_sign * Z[:, ach_col]) + g1
            js = js | {ach_col}
        if g.std() > 1e-9:
            break
        rejections += 1
    g = (g - g.mean()) / g.std()
    s, p = rng.uniform(0.5, 2.0), rng.uniform(0.2, 0.8)
    q = np.quantile(g, 1 - p)
    u = np.tanh(s * (g - q))
    k_plus, k_minus = rng.uniform(0.2, 0.8), rng.uniform(0.0, 0.3)
    flip = rng.random(len(y0))
    y1 = np.where(y0 == 0, flip < k_plus * np.maximum(u, 0), ~(flip < k_minus * np.maximum(-u, 0))).astype(int)
    types = np.select([(y0 == 0) & (y1 == 1), (y0 == 0) & (y1 == 0), (y0 == 1) & (y1 == 1)], [0, 1, 2], default=3)
    params = dict(s=s, p=p, k_plus=k_plus, k_minus=k_minus, lam=lam)
    return World(u, types, {names[j] for j in js}, params, rejections)
