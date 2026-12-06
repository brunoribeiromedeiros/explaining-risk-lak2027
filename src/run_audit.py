# Frozen E-TRIALS audit: A1 (targeting) and the real matrix check.
# Primary estimates average every statistic over SPLITS random halvings of each pair (repeated cross-fitting), so no
# single split drives a result. Both bootstraps reuse the same resamples in every split, so their intervals belong to
# the averaged estimate. Each split's own pooled estimate and interval are kept as well.
# Run from the repository root after src/fetch_etrials.py (about 20 minutes):
#   uv run python src/run_audit.py
# Outputs in outputs/: a1_pairs.csv and real_matrix.csv (averaged, one row per pair and statistic), a1_pooled.json and
# real_matrix_pooled.json (averaged pooled estimates with the reporting rule applied, plus the range over splits), and
# a1_splits.csv (pooled estimate and interval of every statistic in every single split).
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

import audit

# The environment overrides exist only for a quick smoke test; the frozen run uses the defaults.
OUT = os.environ.get('AUDIT_OUT', os.path.join(audit.HERE, '..', 'outputs'))
BOOT = int(os.environ.get('AUDIT_BOOT', 1000))
SPLITS = int(os.environ.get('AUDIT_SPLITS', 11))  # salt 0 is the split of the first frozen run; salts 1 to 10 are redrawn halvings
PAIR_LIMIT = int(os.environ.get('AUDIT_PAIR_LIMIT', 0))
PAIR_SEED, DATASET_SEED = 20270918, 20270919
CONTRAST_BASE = 'risk_a'


def add_contrasts(st):
    """Pair-level contrasts against Risk A, computed resample by resample so their uncertainty is kept."""
    for suffix in [f'_{int(k * 100)}' for k in audit.BUDGETS]:
        for other in ('response', 'risk_b', 'risk_a_white'):
            st[f'gain_{other}_minus_{CONTRAST_BASE}{suffix}'] = st[f'gain_{other}{suffix}'] - st[f'gain_{CONTRAST_BASE}{suffix}']
    for other in ('response', 'risk_b', 'risk_a_white'):
        st[f'autoc_{other}_minus_{CONTRAST_BASE}'] = st[f'autoc_{other}'] - st[f'autoc_{CONTRAST_BASE}']
    return st


def pair_rows(meta, point, within):
    rows = []
    for i, m in meta.items():
        for name, v in point[i].items():
            lo, hi = np.percentile(within[i][name], [2.5, 97.5])
            rows.append(dict(m, statistic=name, estimate=float(v), se=float(within[i][name].std(ddof=1)),
                             ci_low=float(lo), ci_high=float(hi)))
    return pd.DataFrame(rows)


def pool(rows, boot, names):
    """Inverse-variance weighted mean over pairs with weights fixed at the within-pair bootstrap SEs. The interval is
    the 2.5 and 97.5 percentiles of the same weighted mean over dataset-wide student resamples. Reporting rule:
    a difference is stated only when the interval excludes zero; otherwise the upper bound is the reported number."""
    out = {}
    for name in names:
        sub = rows[rows.statistic == name]
        w = 1 / sub.se.to_numpy() ** 2
        est = float(np.sum(w * sub.estimate) / w.sum())
        b = np.sum(w[:, None] * np.stack([boot[p][name] for p in sub.pair_id]), 0) / w.sum()
        lo, hi = np.percentile(b, [2.5, 97.5])
        q = float(np.sum(((sub.estimate - est) / sub.se) ** 2))
        out[name] = dict(pairs=int(len(sub)), estimate=round(est, 4), se=round(float(b.std(ddof=1)), 4),
                         ci_low=round(float(lo), 4), ci_high=round(float(hi), 4),
                         se_ivw_independent=round(float(np.sqrt(1 / w.sum())), 4),
                         excludes_zero=bool(lo > 0 or hi < 0), upper_bound=round(float(hi), 4),
                         cochran_q=round(q, 2), heterogeneity_p=round(float(stats.chi2.sf(q, len(sub) - 1)), 4))
    return out


def main():
    t0 = time.time()
    d, x_cols = audit.load()
    prs = audit.pairs(d)
    prs = prs[:PAIR_LIMIT] if PAIR_LIMIT else prs
    students = np.unique(np.concatenate([p['data']['student_id'].to_numpy() for p in prs]))
    print(f'{len(prs)} distinct arm pairs from {len({p["experiment"] for p in prs})} experiments, '
          f'{sum(p["support"] for p in prs)} support-type pairs, {len(students)} distinct students, {SPLITS} splits')

    # Dataset-wide bootstrap: one draw of student IDs per resample, shared by every pair the student appears in and
    # by every split. Within-pair resamples are also fixed per pair across splits.
    rng = np.random.default_rng(DATASET_SEED)
    counts = np.stack([np.bincount(rng.integers(0, len(students), len(students)), minlength=len(students)).astype(np.uint8)
                       for _ in range(BOOT)])
    within_w = {i: np.random.default_rng([PAIR_SEED, i]).multinomial(len(p['data']), np.full(len(p['data']), 1 / len(p['data'])), size=BOOT)
                for i, p in enumerate(prs)}

    meta, point_sum, within_sum, dataset_sum, rho_sum, split_rows = {}, {}, {}, {}, {}, []
    for salt in range(SPLITS):
        point, within, dataset = {}, {}, {}
        for i, p in enumerate(prs):
            sp = audit.score_pair(p, x_cols, salt)
            n = len(sp['gamma'])
            point[i] = {k: float(v[0]) for k, v in add_contrasts(audit.statistics(sp, np.ones((1, n)))).items()}
            within[i] = add_contrasts(audit.statistics(sp, within_w[i]))
            dataset[i] = add_contrasts(audit.statistics(sp, counts[:, np.searchsorted(students, sp['student_id'])]))
            if salt == 0:
                meta[i] = dict(pair_id=i, experiment=p['experiment'], measure=p['measure'], pair=p['pair'], n=n,
                               treated=round(float(sp['treated']), 4), support=p['support'])
                point_sum[i], within_sum[i], dataset_sum[i] = ({k: 0 for k in point[i]} for _ in range(3))
                rho_sum[i] = np.zeros(2)
            rho_sum[i] += [stats.spearmanr(sp['scores']['risk_a'], sp['scores']['response']).statistic,
                           stats.spearmanr(sp['scores']['risk_a_white'], sp['scores']['response']).statistic]
            for k in point[i]:
                point_sum[i][k] = point_sum[i][k] + point[i][k]
                within_sum[i][k] = within_sum[i][k] + within[i][k]
                dataset_sum[i][k] = dataset_sum[i][k] + dataset[i][k]
        # This split on its own, pooled with its own weights.
        r = pair_rows(meta, point, within)
        names = [s for s in r.statistic.unique() if not s.startswith('share_')]
        for label, sub in (('all', r), ('support', r[r.support])):
            for name, e in pool(sub, dataset, names).items():
                split_rows.append(dict(split=salt, subset=label, statistic=name, estimate=e['estimate'],
                                       ci_low=e['ci_low'], ci_high=e['ci_high']))
        e = [x for x in split_rows if x['split'] == salt and x['subset'] == 'all']
        get = lambda s: next(x['estimate'] for x in e if x['statistic'] == s)
        print(f'split {salt:2d}: top-20% gain risk {get("gain_risk_a_20"):+.3f}, response {get("gain_response_20"):+.3f} '
              f'({time.time() - t0:.0f}s)', flush=True)

    avg = lambda sums: {i: {k: v / SPLITS for k, v in s.items()} for i, s in sums.items()}
    for i in meta:
        meta[i].update(rho_risk_response=round(float(rho_sum[i][0] / SPLITS), 4), rho_white_response=round(float(rho_sum[i][1] / SPLITS), 4))
    r = pair_rows(meta, avg(point_sum), avg(within_sum)).round({'estimate': 5, 'se': 5, 'ci_low': 5, 'ci_high': 5})
    dataset_avg = avg(dataset_sum)
    is_matrix = r.statistic.str.startswith(('matrix_', 'share_'))
    r[~is_matrix].to_csv(os.path.join(OUT, 'a1_pairs.csv'), index=False)
    r[is_matrix].to_csv(os.path.join(OUT, 'real_matrix.csv'), index=False)
    splits = pd.DataFrame(split_rows)
    splits.to_csv(os.path.join(OUT, 'a1_splits.csv'), index=False)

    a1_names = list(r[~is_matrix].statistic.unique())
    m_names = [s for s in r.statistic.unique() if s.startswith('matrix_')]
    a1 = dict(boot=BOOT, splits=SPLITS, seeds=dict(pair=PAIR_SEED, dataset=DATASET_SEED), pooled={})
    rm = dict(boot=BOOT, splits=SPLITS, pooled={}, shares={})
    for label, sub in (('all', r), ('support', r[r.support])):
        for target, names in ((a1, a1_names), (rm, m_names)):
            pooled = pool(sub, dataset_avg, names)
            for name, e in pooled.items():
                s = splits[(splits.subset == label) & (splits.statistic == name)].estimate
                e.update(split_min=round(float(s.min()), 4), split_max=round(float(s.max()), 4), split_sd=round(float(s.std(ddof=1)), 4))
            target['pooled'][label] = pooled
        rm['shares'][label] = {s: round(float(sub[sub.statistic == s].estimate.mean()), 4)
                               for s in r.statistic.unique() if s.startswith('share_')}
        rm['shares'][label]['median_rho_risk_response'] = round(float(sub.drop_duplicates('pair_id').rho_risk_response.median()), 4)
        rm['shares'][label]['median_rho_white_response'] = round(float(sub.drop_duplicates('pair_id').rho_white_response.median()), 4)
    a1.update(pairs=len(prs), experiments=len({p['experiment'] for p in prs}), students=int(len(students)),
              support_pairs=int(sum(p['support'] for p in prs)))
    with open(os.path.join(OUT, 'a1_pooled.json'), 'w') as fh:
        json.dump(a1, fh, indent=1)
    with open(os.path.join(OUT, 'real_matrix_pooled.json'), 'w') as fh:
        json.dump(rm, fh, indent=1)

    for label in ('all', 'support'):
        print(f'\n== {label} pairs, averaged over {SPLITS} splits ==')
        for name in [n for n in a1_names if n.endswith('_20') or n.startswith('autoc')] + m_names:
            e = (a1['pooled'][label] | rm['pooled'][label])[name]
            verdict = 'interval excludes zero' if e['excludes_zero'] else f"includes zero, upper bound {e['upper_bound']:+.3f}"
            print(f"  {name:62s} {e['estimate']:+.3f} [{e['ci_low']:+.3f}, {e['ci_high']:+.3f}]  {verdict}; "
                  f"splits {e['split_min']:+.3f} to {e['split_max']:+.3f}")
    print(f'\ndone in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
