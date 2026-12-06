# Explanations of single students and the true levers of a world. A student's explanation is right when its largest
# attribution falls on a true moderator of the world; two stricter measures use the true gradient of the response
# score, replayed from worlds.draw with the same seed: whether the top feature moves this student's response, and
# whether it is the feature that moves it most. Used by run_matrix.py and run_trial_size.py.
import numpy as np
import pandas as pd

import run_matrix as M
import worlds as W

EXPLANATIONS = ('white-box', 'black-box', 'response-explanation')


def true_gradient(ai, fi, w, Z, y0, ach_col, ach_sign, world):
    """Replays worlds.draw with the same seed and returns d g / d z_j for every student and candidate moderator, where
    g is the response score before its final scaling, and which students' expected effect can move with g."""
    rng = np.random.default_rng(W.world_seed(ai, fi, w))
    n, m = Z.shape

    def sparse():
        k = int(rng.integers(1, 4))
        js = rng.choice(m, size=min(k, m), replace=False)
        beta = rng.normal(0, 1, size=len(js))
        g = Z[:, js] @ beta
        grad = np.zeros((n, m))
        grad[:, js] += beta
        if len(js) >= 2 and rng.random() < 0.5:
            gam = rng.normal(0, 0.7)
            g = g + gam * Z[:, js[0]] * Z[:, js[1]]
            grad[:, js[0]] += gam * Z[:, js[1]]
            grad[:, js[1]] += gam * Z[:, js[0]]
        return g, grad

    while True:
        if fi == 0:
            g, grad = sparse()
        elif fi == 1:
            k = int(rng.integers(1, 4))
            js = rng.choice(m, size=k, replace=True)
            g, grad = np.zeros(n), np.zeros((n, m))
            for j in js:
                t = np.quantile(Z[:, j], rng.uniform(0.2, 0.8))
                above = rng.random() < 0.5
                h = np.maximum(0, Z[:, j] - t) if above else np.maximum(0, t - Z[:, j])
                d = (Z[:, j] > t).astype(float) if above else -(Z[:, j] < t).astype(float)
                coef = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.5)
                g += coef * h
                grad[:, j] += coef * d
        else:
            g1, grad1 = sparse()
            lam = rng.uniform(0.3, 1.0)
            sd1 = g1.std() + 1e-12
            g = lam * (-ach_sign * Z[:, ach_col]) + (g1 - g1.mean()) / sd1
            grad = grad1 / sd1
            grad[:, ach_col] += lam * (-ach_sign)
        if g.std() > 1e-9:
            break
    gs = (g - g.mean()) / g.std()
    s, p = world.params['s'], world.params['p']
    u = np.tanh(s * (gs - np.quantile(gs, 1 - p)))
    assert np.allclose(u, world.u, atol=1e-10), 'the replayed world differs from worlds.draw'
    # A student's expected effect moves with g only where support can change the outcome in the direction u points.
    can_move = ((y0 == 0) & (world.u > 0)) | ((y0 == 1) & (world.u < 0) & (world.params['k_minus'] > 0))
    return grad, can_move


def risk_local(anchor, sample_idx):
    """|contribution| per student and feature for the logistic risk model, which is its exact SHAP value on the logit
    scale, and TreeSHAP per student for the boosting risk model. Both fixed before any world exists."""
    import shap
    X, fail = anchor.X, 1 - anchor.y0
    wb = M.WhiteBox().fit(X, fail)
    Xs = X.iloc[sample_idx]
    contrib = np.abs(wb._design(Xs) * wb.m.coef_[0])
    names = wb.cols + [f'{c}__missing' for c in wb.miss]
    wb_local = pd.DataFrame(contrib, columns=names).T.groupby(lambda n: n.replace('__missing', '')).sum().T[wb.cols].to_numpy()
    bb = M.black_box().fit(X, fail)
    sv = shap.TreeExplainer(bb).shap_values(Xs)
    sv = sv[1] if isinstance(sv, list) else sv
    return {'white-box': wb_local, 'black-box': np.abs(sv)}


def context(anchor):
    """The explained students, the shap_sample of run_matrix.py, and the fixed explanations of the risk models."""
    idx = M.shap_sample(anchor.X).index.to_numpy()
    assert (anchor.X.index == np.arange(len(anchor.X))).all()
    return dict(idx=idx, cols=list(anchor.X.columns), risk=risk_local(anchor, idx),
                cand_idx={c: j for j, c in enumerate(anchor.moderators)})


def local_measures(prefix, absphi, cols, world, cand_idx, grad_s, move_s):
    """absphi: |attribution| of the explained students; grad_s, move_s: their true gradient over the candidates."""
    top = np.argmax(absphi, axis=1)
    top_names = np.array(cols)[top]
    mods = world.moderators
    n_cand = len(cand_idx)
    is_cand = np.array([t in cand_idx for t in top_names])
    out = {f'{prefix}_local_top1_is_moderator': float(np.mean([t in mods for t in top_names])),
           f'{prefix}_local_top1_chance': float(is_cand.mean() * len(mods) / n_cand),
           f'{prefix}_local_distinct_top1': int(len(set(top_names)))}
    absg = np.abs(grad_s)
    active = absg > 1e-12
    lever = move_s & active.any(1)
    if lever.sum() == 0:
        out.update({f'{prefix}_local_{k}': np.nan for k in ('active_hit', 'active_chance', 'truetop_hit', 'truetop_chance')})
        out['local_lever_students'] = 0.0
        return out
    pos = np.array([cand_idx.get(t, -1) for t in top_names])
    hit_active = np.array([pos[i] >= 0 and active[i, pos[i]] for i in range(len(pos))])
    true_top = np.argmax(absg, axis=1)
    hit_top = pos == true_top
    out.update({
        f'{prefix}_local_active_hit': float(hit_active[lever].mean()),
        f'{prefix}_local_active_chance': float((is_cand * active.sum(1) / n_cand)[lever].mean()),
        f'{prefix}_local_truetop_hit': float(hit_top[lever].mean()),
        f'{prefix}_local_truetop_chance': float((is_cand / n_cand)[lever].mean()),
        'local_lever_students': float(lever.mean())})
    return out


def world_local(ctx, fi, w, world, resp_local, explanations=EXPLANATIONS):
    """All per-student measures of one world for the given explanations."""
    anchor, loc = ctx['anchor'], ctx['local']
    grad, can_move = true_gradient(ctx['ai'], fi, w, ctx['Z'], anchor.y0, ctx['ach_col'], anchor.achievement_sign, world)
    grad_s, move_s = grad[loc['idx']], can_move[loc['idx']]
    out = {}
    for e in explanations:
        absphi = resp_local if e == 'response-explanation' else loc['risk'][e]
        out.update(local_measures(e, absphi, loc['cols'], world, loc['cand_idx'], grad_s, move_s))
    return out
