# Study M: the risk by response matrix on three real anchors with simulated,
# exactly known response types. Every world also holds a simulated randomized trial on the anchor's
# students, a response ranking estimated from it and an explanation of that estimated response.
# Every world also scores explanations of single students against the
# world's true moderators and true levers (local_explain.py). Run from the repository root:
#   uv run python src/run_matrix.py [--pilot]
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchors as A  # noqa: E402
import worlds as W  # noqa: E402
import local_explain as L  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 42


class WhiteBox:
    """Logistic regression on median-imputed, standardised features plus missing indicators (section 5.1)."""

    def fit(self, X, y):
        self.cols = list(X.columns)
        self.miss = [c for c in self.cols if X[c].isna().any()]
        self.med = X.median()
        Z = self._design(X, fit=True)
        self.m = LogisticRegression(C=1.0, max_iter=5000).fit(Z, y)
        return self

    def _design(self, X, fit=False):
        Z = X.fillna(self.med)
        for c in self.miss:
            Z[f'{c}__missing'] = X[c].isna().astype(float)
        if fit:
            self.mu, sd = Z.mean(), Z.std(ddof=0)
            self.sd = sd.where(sd > 0, 1.0)
        return ((Z - self.mu) / self.sd).to_numpy()

    def predict_proba(self, X):
        return self.m.predict_proba(self._design(X))

    def importance(self, X):
        Z = self._design(X)
        contrib = np.abs(Z * self.m.coef_[0]).mean(0)
        names = self.cols + [f'{c}__missing' for c in self.miss]
        imp = pd.Series(contrib, index=names)
        imp.index = [n.replace('__missing', '') for n in imp.index]
        signed = pd.Series(self.m.coef_[0], index=names)
        return imp.groupby(level=0).sum().reindex(self.cols), signed


def black_box():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, random_state=SEED)


def shap_sample(X):
    return X.sample(min(2000, len(X)), random_state=SEED)


def risk_pipeline(anchor):
    """Out-of-fold predicted failure and global explanations. Runs once per anchor, before any world exists."""
    X, fail = anchor.X, 1 - anchor.y0
    oof = {'white-box': np.zeros(len(X)), 'black-box': np.zeros(len(X))}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, fail):
        oof['white-box'][te] = WhiteBox().fit(X.iloc[tr], fail[tr]).predict_proba(X.iloc[te])[:, 1]
        oof['black-box'][te] = black_box().fit(X.iloc[tr], fail[tr]).predict_proba(X.iloc[te])[:, 1]
    wb = WhiteBox().fit(X, fail)
    wb_imp, wb_coef = wb.importance(X)
    bb = black_box().fit(X, fail)
    sample = shap_sample(X)
    import shap
    sv = shap.TreeExplainer(bb).shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    bb_imp = pd.Series(np.abs(sv).mean(0), index=X.columns)
    return dict(
        oof=oof,
        auc={k: float(roc_auc_score(fail, v)) for k, v in oof.items()},
        importance={'white-box': wb_imp.sort_values(ascending=False), 'black-box': bb_imp.sort_values(ascending=False)},
        coefficients=wb_coef)


def pipeline_hash(p):
    h = hashlib.sha256()
    for k in sorted(p['oof']):
        h.update(p['oof'][k].tobytes())
    for k in sorted(p['importance']):
        h.update(p['importance'][k].to_numpy().tobytes())
    return h.hexdigest()


def top_k(score, k):
    return np.argsort(-score, kind='stable')[:k]


def _fit_pass(make, X, y):
    """Probability of passing; a constant when an arm of a fold holds a single outcome."""
    if len(np.unique(y)) < 2:
        c = float(y[0])
        return lambda Xn: np.full(len(Xn), c)
    m = make().fit(X, y)
    return lambda Xn: m.predict_proba(Xn)[:, 1]


def estimated_response(X, types, seed):
    """A randomized trial on all students of the anchor, half assigned support, with the
    outcome each student's type implies, then cross-fitted T-learners that rank students by estimated response."""
    rng = np.random.default_rng([seed, 6])
    t = (rng.random(len(X)) < 0.5).astype(int)
    y1 = np.isin(types, (0, 2)).astype(int)
    y0 = np.isin(types, (2, 3)).astype(int)
    y = np.where(t == 1, y1, y0)
    tau = {'boost': np.zeros(len(X)), 'logit': np.zeros(len(X))}
    for tr, te in StratifiedKFold(2, shuffle=True, random_state=SEED).split(X, t):
        for name, make in (('boost', black_box), ('logit', WhiteBox)):
            arm = {a: tr[t[tr] == a] for a in (0, 1)}
            p = {a: _fit_pass(make, X.iloc[arm[a]], y[arm[a]]) for a in (0, 1)}
            tau[name][te] = p[1](X.iloc[te]) - p[0](X.iloc[te])
    return tau


def response_explanation_local(X, tau):
    """TreeSHAP of a boosting regressor fitted to the estimated response, the same tool as the risk explanation:
    the features ranked by mean |SHAP| and the |SHAP| of each explained student."""
    import shap
    m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
                                      random_state=SEED).fit(X, tau)
    sv = np.abs(shap.TreeExplainer(m).shap_values(shap_sample(X)))
    return list(pd.Series(sv.mean(0), index=X.columns).sort_values(ascending=False).index), sv


def response_explanation(X, tau):
    return response_explanation_local(X, tau)[0]


def lever_measures(prefix, feats, world, candidates):
    """Chance: the expected overlap if the true moderators were an equally sized random draw from the candidate
    moderators, given how many of the explanation's top 3 are candidates at all."""
    top3 = set(feats[:3])
    return {f'{prefix}_top1_is_moderator': feats[0] in world.moderators,
            f'{prefix}_top3_moderators': len(top3 & world.moderators),
            f'{prefix}_top3_chance': len(top3 & candidates) * len(world.moderators) / len(candidates)}


N_JOBS = int(os.environ.get('LAK_JOBS', os.cpu_count() or 1))  # every world has its own seed, so results do not depend on it


def world_chunk(ctx, fi, fam, ws):
    ai, anchor, pipe = ctx['ai'], ctx['anchor'], ctx['pipe']
    n, candidates = len(anchor.X), set(anchor.moderators)
    rows, rejections = [], 0
    for w in ws:
        world = W.draw(ai, fi, w, ctx['Z'], anchor.moderators, anchor.y0, ctx['ach_col'], anchor.achievement_sign)
        rejections += world.rejections
        types = world.types
        n_pers = int((types == 0).sum())
        base = dict(anchor=anchor.name, family=fam, world=w, **world.params,
                    n_moderators=len(world.moderators), moderators='|'.join(sorted(world.moderators)),
                    **{f'pop_{t}': s for t, s in zip(W.TYPES, np.bincount(types, minlength=4) / n)})
        lever = {}
        for m in pipe['importance']:
            lever.update(lever_measures(m, ctx['top_feats'][m], world, candidates))
        tau = estimated_response(anchor.X, types, W.world_seed(ai, fi, w))
        resp_feats, resp_local = response_explanation_local(anchor.X, tau['boost'])
        lever.update(lever_measures('response-explanation', resp_feats, world, candidates))
        lever['response-explanation_top3'] = '|'.join(resp_feats[:3])
        lever.update(L.world_local(ctx, fi, w, world, resp_local))
        oracle_key = np.lexsort((-world.u, -(types == 0).astype(int)))
        for bname, k in ctx['budgets'].items():
            row = dict(base, budget=bname, k=k, **lever)
            for m in pipe['oof']:
                row[f'alignment_{m}'] = stats.spearmanr(pipe['oof'][m], world.u).statistic
            for m in tau:
                row[f'estimation_{m}'] = stats.spearmanr(tau[m], world.u).statistic
            lists = {'white-box': top_k(pipe['oof']['white-box'], k), 'black-box': top_k(pipe['oof']['black-box'], k),
                     'response-ideal': top_k(world.u, k), 'oracle': oracle_key[:k],
                     'response-t-boost': top_k(tau['boost'], k), 'response-t-logit': top_k(tau['logit'], k)}
            pop_shares = np.bincount(types, minlength=4) / n
            row.update({f'random_{t}': s for t, s in zip(W.TYPES, pop_shares)})
            row['random_net_gain'] = 100 * (pop_shares[0] - pop_shares[3])
            row['random_capture'] = k / n
            for lname, idx in lists.items():
                shares, gain, capture = list_metrics(types, idx, n_pers)
                row.update({f'{lname}_{t}': s for t, s in shares.items()})
                row[f'{lname}_net_gain'] = gain
                row[f'{lname}_capture'] = capture
            rows.append(row)
    return rows, rejections, pipeline_hash(pipe)


def list_metrics(types, idx, n_pers):
    t = types[idx]
    shares = np.bincount(t, minlength=4) / len(t)
    return dict(zip(W.TYPES, shares)), 100 * (shares[0] - shares[3]), (t == 0).sum() / max(n_pers, 1)


def run(pilot):
    n_worlds = 20 if pilot else 500
    out = os.path.join(HERE, '..', 'outputs', 'pilot' if pilot else '')
    os.makedirs(os.path.join(out, 'figures'), exist_ok=True)
    rows, pipe_report = [], {}
    for ai, loader in enumerate(A.ANCHORS):
        anchor = loader()
        n = len(anchor.X)
        pipe = risk_pipeline(anchor)
        h_before = pipeline_hash(pipe)
        Z = W.standardise(anchor.X[anchor.moderators].to_numpy())
        ach_col = anchor.moderators.index(anchor.achievement)
        budgets = {'K=20%': int(round(0.2 * n)), 'K=failure rate': int(round((1 - anchor.y0.mean()) * n))}
        top_feats = {m: list(imp.index) for m, imp in pipe['importance'].items()}
        local = L.context(anchor)
        rejections = 0
        print(f"\n{anchor.name}: N={n}, features {anchor.X.shape[1]}, candidates {len(anchor.moderators)}, failure rate {1 - anchor.y0.mean():.3f}, AUC white-box {pipe['auc']['white-box']:.3f}, "
              f"black-box {pipe['auc']['black-box']:.3f}")
        for m, imp in pipe['importance'].items():
            print(f"  {m} top features: " + ', '.join(f'{k} {v:.3f}' for k, v in imp.head(5).items()))
        ctx = dict(ai=ai, anchor=anchor, pipe=pipe, Z=Z, ach_col=ach_col, budgets=budgets, top_feats=top_feats, local=local)
        chunks = [list(range(i, min(i + 10, n_worlds))) for i in range(0, n_worlds, 10)]
        for fi, fam in enumerate(W.FAMILIES):
            done = Parallel(n_jobs=N_JOBS)(delayed(world_chunk)(ctx, fi, fam, c) for c in chunks)
            for chunk_rows, chunk_rejections, chunk_hash in done:
                assert chunk_hash == h_before, 'the risk pipeline changed inside a worker'
                rows.extend(chunk_rows)
                rejections += chunk_rejections
            print(f"  {fam}: {n_worlds} worlds done", flush=True)
        h_after = pipeline_hash(pipe)
        pipe_report[anchor.name] = dict(
            n=n, n_features=int(anchor.X.shape[1]), n_candidates=len(anchor.moderators), failure_rate=float(1 - anchor.y0.mean()), auc=pipe['auc'], hash_before=h_before, hash_after=h_after,
            invariant=h_before == h_after, rejections=rejections,
            importance={m: imp.round(5).to_dict() for m, imp in pipe['importance'].items()},
            white_box_coefficients=pipe['coefficients'].round(5).to_dict())
        for e in ('white-box', 'black-box'):
            tops = pd.Series(np.array(local['cols'])[np.argmax(local['risk'][e], axis=1)]).value_counts(normalize=True)
            pipe_report[anchor.name][f'{e}_local_top1_shares'] = tops.round(4).to_dict()
        print(f"  H1 risk pipeline invariant across worlds: {h_before == h_after}; rejected draws {rejections}")

    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(out, 'm_worlds.csv'), index=False)
    with open(os.path.join(out, 'm_risk_pipeline.json'), 'w') as f:
        json.dump(pipe_report, f, indent=2)
    summarise(r)
    figure(r, pipe_report, os.path.join(out, 'figures', 'm_matrix.png'))


def summarise(r):
    k = r[r.budget == 'K=20%']
    print('\n=== Study M at K = 20%: net passes per 100 supported, 5th / 50th / 95th percentile over worlds ===')
    lists = ('random', 'white-box', 'black-box', 'response-t-boost', 'response-t-logit', 'response-ideal', 'oracle')
    for (anchor, fam), s in k.groupby(['anchor', 'family'], sort=False):
        cells = '  '.join(f"{l} {s[f'{l}_net_gain'].quantile(.05):+5.1f}/{s[f'{l}_net_gain'].median():+5.1f}/{s[f'{l}_net_gain'].quantile(.95):+5.1f}" for l in lists)
        print(f"{anchor:15s} {fam:13s} {cells}")
    print('\n=== Composition of the white-box risk list vs oracle at K = 20% (means) ===')
    for (anchor, fam), s in k.groupby(['anchor', 'family'], sort=False):
        comp = ' '.join(f"{t[:5]} {s[f'white-box_{t}'].mean():.2f}" for t in W.TYPES)
        orc = ' '.join(f"{t[:5]} {s[f'oracle_{t}'].mean():.2f}" for t in W.TYPES)
        print(f"{anchor:15s} {fam:13s} risk list: {comp} | oracle: {orc} | capture risk {s['white-box_capture'].median():.2f} oracle {s['oracle_capture'].median():.2f}")
    print('\n=== H2: 5-95% width of net gain, risk lists vs random ===')
    for (anchor, fam), s in k.groupby(['anchor', 'family'], sort=False):
        width = lambda c: s[c].quantile(.95) - s[c].quantile(.05)
        print(f"{anchor:15s} {fam:13s} random {width('random_net_gain'):.1f}  white-box {width('white-box_net_gain'):.1f}  black-box {width('black-box_net_gain'):.1f}")
    print('\n=== H3: worlds with |alignment| < 0.1 (white-box), net gain of white-box list minus random ===')
    for (anchor, fam), s in k.groupby(['anchor', 'family'], sort=False):
        z = s[s['alignment_white-box'].abs() < 0.1]
        d = z['white-box_net_gain'] - z['random_net_gain']
        print(f"{anchor:15s} {fam:13s} worlds {len(z):4d}  range [{d.min():+.1f}, {d.max():+.1f}]" if len(z) else f"{anchor:15s} {fam:13s} worlds 0")
    print('\n=== H4: top-3 explanation features that are true moderators, mean vs chance ===')
    for (anchor, fam), s in k.groupby(['anchor', 'family'], sort=False):
        print(f"{anchor:15s} {fam:13s} white-box {s['white-box_top3_moderators'].mean():.2f} (chance {s['white-box_top3_chance'].mean():.2f})  "
              f"black-box {s['black-box_top3_moderators'].mean():.2f} (chance {s['black-box_top3_chance'].mean():.2f})  "
              f"response {s['response-explanation_top3_moderators'].mean():.2f} (chance {s['response-explanation_top3_chance'].mean():.2f})")
    print('\n=== Revision 6: estimated response, median Spearman with true uplift, and median capture at K = 20% ===')
    for (anchor, fam), s in k.groupby(['anchor', 'family'], sort=False):
        print(f"{anchor:15s} {fam:13s} rho boost {s['estimation_boost'].median():+.2f} logit {s['estimation_logit'].median():+.2f}  "
              f"capture risk-wb {s['white-box_capture'].median():.2f} t-boost {s['response-t-boost_capture'].median():.2f} "
              f"t-logit {s['response-t-logit_capture'].median():.2f} ideal {s['response-ideal_capture'].median():.2f}")
    print('\n=== H5: median net gain, white-box minus black-box ===')
    for (anchor, fam), s in k.groupby(['anchor', 'family'], sort=False):
        print(f"{anchor:15s} {fam:13s} {s['white-box_net_gain'].median() - s['black-box_net_gain'].median():+.1f}")


def figure(r, pipe_report, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k = r[r.budget == 'K=20%']
    colors = {'persuadable': '#2f7d4f', 'lost cause': '#c98b2b', 'sure thing': '#4a78b0', 'sleeping dog': '#b8423a'}
    anchors = list(dict.fromkeys(k.anchor))
    fig, axes = plt.subplots(2, len(anchors), figsize=(4.2 * len(anchors), 7), gridspec_kw={'height_ratios': [3, 2]})
    for j, anchor in enumerate(anchors):
        s = k[k.anchor == anchor]
        ax = axes[0, j]
        labels = ['random', 'white-box', 'black-box', 'oracle']
        bottom = np.zeros(len(labels))
        for t in W.TYPES:
            vals = np.array([s[f'{l}_{t}'].mean() for l in labels])
            ax.bar(labels, vals, bottom=bottom, color=colors[t], label=t)
            bottom += vals
        ax.set_title(f"{anchor}\nstudents supported at K = 20%, mean over worlds", fontsize=9)
        ax.set_ylim(0, 1)
        if j == 0:
            ax.legend(fontsize=7, loc='upper left')
        imp = pd.Series(pipe_report[anchor]['importance']['white-box']).sort_values().tail(6)
        axes[1, j].barh(imp.index, imp.values, color='#555555')
        axes[1, j].set_title('white-box explanation, identical in every world', fontsize=9)
        axes[1, j].tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    print(f'\nfigure: {os.path.relpath(path)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', action='store_true')
    run(ap.parse_args().pilot)
