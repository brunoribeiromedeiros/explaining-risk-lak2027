# Random-effects pooling of the frozen E-TRIALS audit (plan decision D8, 23 Sept 2026).
# run_audit.py pools pairs with fixed inverse-variance weights and takes its interval from a dataset-wide student
# bootstrap that never refits the models. The response gain varies between pairs by far more than those intervals
# allow (Cochran Q = 88.4 on 37 df), and pairs from one experiment share arms. This script re-pools the frozen
# per-pair estimates, which are averaged over 11 halvings, without refitting anything.
#
# Primary, one effect per experiment: the pairs of an experiment are combined by inverse variance, experiments are
# pooled with DerSimonian-Laird random-effects weights, and the 95 percent interval is the Hartung-Knapp interval on
# a t distribution with (experiments - 1) df. The interval scale comes from how much the experiments' own estimates
# disperse, which includes the variation from fitting each experiment's models, and the experiment is the unit that
# is independent, so shared arms do not count twice.
# Sensitivity, one effect per pair: DerSimonian-Laird over pairs, with a percentile interval over BOOT resamples of
# experiments. Its intervals are too narrow when there are few experiments, as in the 8-experiment support subset.
# The reporting rule is unchanged: a difference is stated only when its interval excludes zero, otherwise the upper
# end of the interval is the reported bound.
# Run from the repository root, in under a minute:
#   uv run python src/pool_random_effects.py
# Output: outputs/a1_pooled_re.json, primary under "pooled", sensitivity under "sensitivity", each split into the
# audit statistics and the real matrix statistics, for all pairs and for the support pairs.
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'outputs')
BOOT, SEED = 1000, 20270923


def dl(est, se):
    """DerSimonian-Laird random-effects mean, random-effects weights, between-unit variance tau^2 and Cochran Q."""
    w = 1 / se ** 2
    fixed = np.sum(w * est) / w.sum()
    q = float(np.sum(w * (est - fixed) ** 2))
    c = w.sum() - np.sum(w ** 2) / w.sum()
    tau2 = max(0.0, (q - (len(est) - 1)) / c) if c > 0 else 0.0
    wr = 1 / (se ** 2 + tau2)
    return float(np.sum(wr * est) / wr.sum()), wr, tau2, q


def per_experiment(sub):
    """One effect per experiment: inverse-variance mean of its pairs."""
    g = sub.assign(w=1 / sub.se ** 2, we=sub.estimate / sub.se ** 2).groupby('experiment')[['w', 'we']].sum()
    return (g.we / g.w).to_numpy(), np.sqrt(1 / g.w).to_numpy()


def entry(est, lo, hi, **extra):
    return dict(estimate=round(float(est), 4), ci_low=round(float(lo), 4), ci_high=round(float(hi), 4),
                excludes_zero=bool(lo > 0 or hi < 0), upper_bound=round(float(hi), 4), **extra)


def primary(rows, names):
    out = {}
    for name in names:
        sub = rows[rows.statistic == name]
        est, se = per_experiment(sub)
        m, wr, tau2, q = dl(est, se)
        k = len(est)
        half = stats.t.ppf(.975, k - 1) * np.sqrt(np.sum(wr * (est - m) ** 2) / ((k - 1) * wr.sum()))
        out[name] = entry(m, m - half, m + half, pairs=int(len(sub)), experiments=int(k),
                          tau=round(float(np.sqrt(tau2)), 4), cochran_q=round(q, 2))
    return out


def sensitivity(rows, names):
    out = {}
    exps = rows.experiment.unique()
    rng = np.random.default_rng(SEED)
    draws = [rng.choice(exps, len(exps), replace=True) for _ in range(BOOT)]
    for name in names:
        sub = rows[rows.statistic == name]
        m, _, tau2, q = dl(sub.estimate.to_numpy(), sub.se.to_numpy())
        by_exp = {e: g for e, g in sub.groupby('experiment')}
        boot = np.array([dl(*(lambda g: (g.estimate.to_numpy(), g.se.to_numpy()))(pd.concat([by_exp[e] for e in d])))[0]
                         for d in draws])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[name] = entry(m, lo, hi, pairs=int(len(sub)), tau=round(float(np.sqrt(tau2)), 4), cochran_q=round(q, 2))
    return out


def main():
    a1 = pd.read_csv(os.path.join(OUT, 'a1_pairs.csv'))
    rm = pd.read_csv(os.path.join(OUT, 'real_matrix.csv'))
    rm = rm[rm.statistic.str.startswith('matrix_')]
    res = dict(primary='one effect per experiment; DerSimonian-Laird random effects; Hartung-Knapp interval',
               sensitivity='one effect per pair; DerSimonian-Laird random effects; percentile interval over experiment resamples',
               boot=BOOT, seed=SEED, pooled={}, sensitivity_pooled={})
    for label in ('all', 'support'):
        res['pooled'][label], res['sensitivity_pooled'][label] = {}, {}
        for df in (a1, rm):
            s = df if label == 'all' else df[df.support]
            names = list(s.statistic.unique())
            res['pooled'][label].update(primary(s, names))
            res['sensitivity_pooled'][label].update(sensitivity(s, names))
    with open(os.path.join(OUT, 'a1_pooled_re.json'), 'w') as fh:
        json.dump(res, fh, indent=1)

    for key in ('pooled', 'sensitivity_pooled'):
        n = sum(len(res[key][l]) for l in ('all', 'support'))
        x = sum(v['excludes_zero'] for l in ('all', 'support') for v in res[key][l].values())
        print(f'{key}: {n} statistics, {x} intervals exclude zero')
    for label in ('all', 'support'):
        print(f'\n== {label} pairs, primary [sensitivity] ==')
        for name, e in res['pooled'][label].items():
            s = res['sensitivity_pooled'][label][name]
            if name.endswith('_20') or name.startswith(('autoc', 'matrix')) or e['excludes_zero'] or s['excludes_zero']:
                flag = 'EXCLUDES ZERO' if e['excludes_zero'] else f"bound {e['upper_bound']:+.3f}"
                print(f"  {name:62s} {e['estimate']:+.4f} [{e['ci_low']:+.4f}, {e['ci_high']:+.4f}] {flag:14s}"
                      f"  [{s['estimate']:+.4f} ({s['ci_low']:+.4f}, {s['ci_high']:+.4f}){' EXCL' if s['excludes_zero'] else ''}]")


if __name__ == '__main__':
    main()
