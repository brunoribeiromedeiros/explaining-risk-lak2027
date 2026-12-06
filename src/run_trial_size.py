# Study T: the same worlds as study M on OULAD and E-TRIALS, with the simulated randomized trial run on a
# random subset of students of a given size instead of on every student. Only the trial changes: the worlds, the
# estimators, the response explanation, read for the whole list and for single students, and the lists are those
# of run_matrix.py. The frozen study M outputs are read,
# never written. A full-size run on the first worlds of each pattern must reproduce m_worlds.csv exactly. Run from
# the repository root:
#   uv run python src/run_trial_size.py
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchors as A  # noqa: E402
import worlds as W  # noqa: E402
import run_matrix as M  # noqa: E402
import local_explain as L  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'outputs')
SIZES = (357, 1000, 3000, 10000)
N_WORLDS = 500
N_CHECK = 10
LISTS = ('response-t-boost', 'response-t-logit')


def trial_response(X, types, seed, n_trial):
    """A randomized trial on n_trial students drawn at random, half assigned support, then the cross-fitted T-learners
    of run_matrix.estimated_response. Trial students get their out-of-fold estimate; every other student gets the
    mean of the two fold models."""
    n = len(X)
    rng = np.random.default_rng([seed, 7, n_trial])
    idx = np.sort(rng.choice(n, size=n_trial, replace=False))
    t = (rng.random(n_trial) < 0.5).astype(int)
    y1 = np.isin(types[idx], (0, 2)).astype(int)
    y0 = np.isin(types[idx], (2, 3)).astype(int)
    y = np.where(t == 1, y1, y0)
    rest = np.setdiff1d(np.arange(n), idx)
    tau = {'boost': np.zeros(n), 'logit': np.zeros(n)}
    for tr, te in StratifiedKFold(2, shuffle=True, random_state=M.SEED).split(idx, t):
        for name, make in (('boost', M.black_box), ('logit', M.WhiteBox)):
            arm = {a: idx[tr[t[tr] == a]] for a in (0, 1)}
            ytr = {a: y[tr[t[tr] == a]] for a in (0, 1)}
            p = {a: M._fit_pass(make, X.iloc[arm[a]], ytr[a]) for a in (0, 1)}
            tau[name][idx[te]] = p[1](X.iloc[idx[te]]) - p[0](X.iloc[idx[te]])
            tau[name][rest] += 0.5 * (p[1](X.iloc[rest]) - p[0](X.iloc[rest]))
    return tau


def world_chunk(ctx, fi, fam, ws, sizes):
    ai, anchor = ctx['ai'], ctx['anchor']
    n, candidates = len(anchor.X), set(anchor.moderators)
    rows = []
    for w in ws:
        world = W.draw(ai, fi, w, ctx['Z'], anchor.moderators, anchor.y0, ctx['ach_col'], anchor.achievement_sign)
        types = world.types
        n_pers = int((types == 0).sum())
        seed = W.world_seed(ai, fi, w)
        oracle_key = np.lexsort((-world.u, -(types == 0).astype(int)))
        for size in sizes:
            if size == 'all':
                tau = M.estimated_response(anchor.X, types, seed)
            else:
                tau = trial_response(anchor.X, types, seed, size)
            feats, resp_local = M.response_explanation_local(anchor.X, tau['boost'])
            lever = M.lever_measures('response-explanation', feats, world, candidates)
            lever.update(L.world_local(ctx, fi, w, world, resp_local, ('response-explanation',)))
            for bname, k in ctx['budgets'].items():
                row = dict(anchor=anchor.name, family=fam, world=w, trial=size if size != 'all' else n, budget=bname, k=k,
                           moderators='|'.join(sorted(world.moderators)), **lever)
                row['response-explanation_top3'] = '|'.join(feats[:3])
                for m in tau:
                    row[f'estimation_{m}'] = stats.spearmanr(tau[m], world.u).statistic
                lists = {'oracle': oracle_key[:k], 'response-t-boost': M.top_k(tau['boost'], k),
                         'response-t-logit': M.top_k(tau['logit'], k)}
                for lname, sel in lists.items():
                    shares, gain, capture = M.list_metrics(types, sel, n_pers)
                    row[f'{lname}_net_gain'] = gain
                    row[f'{lname}_capture'] = capture
                rows.append(row)
    return rows


def run(pilot):
    global N_WORLDS, N_CHECK, OUT
    if pilot:
        N_WORLDS, N_CHECK, OUT = 5, 2, os.path.join(OUT, 'pilot')
    rows, checks = [], []
    for ai, loader in enumerate(A.ANCHORS):
        if ai == 0:
            continue
        anchor = loader()
        n = len(anchor.X)
        Z = W.standardise(anchor.X[anchor.moderators].to_numpy())
        ctx = dict(ai=ai, anchor=anchor, Z=Z, ach_col=anchor.moderators.index(anchor.achievement), local=L.context(anchor),
                   budgets={'K=20%': int(round(0.2 * n)), 'K=failure rate': int(round((1 - anchor.y0.mean()) * n))})
        print(f'\n{anchor.name}: N={n}, trial sizes {SIZES}', flush=True)
        for fi, fam in enumerate(W.FAMILIES):
            # Each block is kept in t_parts so that a run that stops can resume; the parts are removed at the end.
            part = os.path.join(OUT, 't_parts', f'{ai}_{fi}')
            if os.path.exists(part + '_rows.csv'):
                rows.extend(pd.read_csv(part + '_rows.csv').to_dict('records'))
                checks.extend(pd.read_csv(part + '_checks.csv').to_dict('records'))
                print(f'  {fam}: resumed from {os.path.relpath(part)}', flush=True)
                continue
            chunks = [list(range(i, min(i + 5, N_WORLDS))) for i in range(0, N_WORLDS, 5)] if not pilot else [[w] for w in range(N_WORLDS)]
            block, block_checks = [], []
            for chunk_rows in Parallel(n_jobs=M.N_JOBS)(delayed(world_chunk)(ctx, fi, fam, c, SIZES) for c in chunks):
                block.extend(chunk_rows)
            for chunk_rows in Parallel(n_jobs=M.N_JOBS)(delayed(world_chunk)(ctx, fi, fam, [w], ('all',)) for w in range(N_CHECK)):
                block_checks.extend(chunk_rows)
            os.makedirs(os.path.dirname(part), exist_ok=True)
            pd.DataFrame(block_checks).to_csv(part + '_checks.csv', index=False)
            pd.DataFrame(block).to_csv(part + '_rows.csv', index=False)
            rows.extend(block)
            checks.extend(block_checks)
            print(f'  {fam}: {N_WORLDS} worlds at {len(SIZES)} trial sizes done', flush=True)
    r = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    r.to_csv(os.path.join(OUT, 't_trial_size.csv'), index=False)
    r = pd.read_csv(os.path.join(OUT, 't_trial_size.csv'))
    verify(pd.DataFrame(checks))
    summarise(r)
    import shutil
    shutil.rmtree(os.path.join(OUT, 't_parts'), ignore_errors=True)


def verify(c):
    """The full-size trial of this script must reproduce the frozen study M values world by world."""
    m = pd.read_csv(os.path.join(HERE, '..', 'outputs', 'm_worlds.csv'))
    key = ['anchor', 'family', 'world', 'budget']
    cols = ['response-t-boost_capture', 'response-t-logit_capture', 'response-t-boost_net_gain',
            'response-t-logit_net_gain', 'oracle_net_gain', 'estimation_boost', 'estimation_logit',
            'response-explanation_top1_is_moderator', 'response-explanation_top3',
            'response-explanation_local_top1_is_moderator', 'response-explanation_local_top1_chance',
            'response-explanation_local_truetop_hit', 'response-explanation_local_truetop_chance']
    j = c.merge(m[key + cols], on=key, suffixes=('', '_m'))
    assert len(j) == len(c), 'check rows missing from m_worlds.csv'
    bad = []
    for col in cols:
        a, b = j[col], j[f'{col}_m']
        numeric = pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a)
        same = np.isclose(a.astype(float), b.astype(float), atol=1e-12) if numeric else (a.astype(str) == b.astype(str))
        if not same.all():
            bad.append(col)
    print(f'\nReproduction check: {len(j)} rows at full trial size against m_worlds.csv, mismatching columns: {bad or "none"}')
    assert not bad, 'the full-size trial does not reproduce study M'


def summarise(r):
    m = pd.read_csv(os.path.join(HERE, '..', 'outputs', 'm_worlds.csv'))
    m = m[(m.budget == 'K=20%') & (m.anchor != 'Cortez & Silva')]
    k = r[r.budget == 'K=20%']
    print('\n=== K = 20%: medians over worlds by trial size; the last row of each anchor is study M, every student ===')
    for anchor in dict.fromkeys(k.anchor):
        full = m[m.anchor == anchor]
        for size, s in list(k[k.anchor == anchor].groupby('trial')) + [('all', full)]:
            orc = s['oracle_net_gain'].median()
            print(f"{anchor:9s} trial {str(size):>6s}  capture boost {s['response-t-boost_capture'].median():.2f} "
                  f"logit {s['response-t-logit_capture'].median():.2f}  share of perfect boost "
                  f"{s['response-t-boost_net_gain'].median() / orc:.2f} logit {s['response-t-logit_net_gain'].median() / orc:.2f}  "
                  f"rho boost {s['estimation_boost'].median():+.2f}  top1 moderator {s['response-explanation_top1_is_moderator'].mean():.2f}  "
                  f"per student {s['response-explanation_local_top1_is_moderator'].mean():.2f} "
                  f"(chance {s['response-explanation_local_top1_chance'].mean():.2f})")


if __name__ == '__main__':
    run('--pilot' in sys.argv)
