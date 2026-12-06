# Study E summary: for each anchor, trial size and estimator, the median capture, the median net gain as a share of
# the perfect list's, the share of worlds in which the response list beats both risk lists in the same world, and the
# median Spearman correlation with the true response, all at K = 20%. The perfect and risk lists come from the frozen
# m_worlds.csv on the same worlds. The crossing point is the first trial size at which the median share exceeds the
# better risk list's by 3 points, the rule of the paper. Run from the repository root:
#   uv run python src/estimators_summary.py [--pilot]
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'outputs')
RISK = ('white-box', 'black-box')
ORDER = ('t-logit', 't-boost', 'x-boost', 'dr-boost', 'r-boost', 'causal-forest')


def main():
    src = os.path.join(OUT, 'pilot') if '--pilot' in sys.argv else OUT
    r = pd.read_csv(os.path.join(src, 'e_estimators.csv'))
    m = pd.read_csv(os.path.join(OUT, 'm_worlds.csv'))
    m = m[m.budget == 'K=20%'][['anchor', 'family', 'world', 'oracle_net_gain'] + [f'{l}_{c}' for l in RISK for c in ('net_gain', 'capture')]]
    j = r.merge(m, on=['anchor', 'family', 'world'])
    assert len(j) == len(r), 'every world must be in m_worlds.csv'
    j['beats_risk'] = j.net_gain > j[[f'{l}_net_gain' for l in RISK]].max(axis=1)
    out = []
    for (a, t, e), s in j.groupby(['anchor', 'trial', 'estimator']):
        orc = s.oracle_net_gain.median()
        out.append(dict(anchor=a, trial=t, estimator=e, worlds=len(s), capture=s.capture.median(), share=s.net_gain.median() / orc,
                        wins=s.beats_risk.mean(), rho=s.rho.median(),
                        risk_share=max(s[f'{l}_net_gain'].median() for l in RISK) / orc,
                        risk_capture=max(s[f'{l}_capture'].median() for l in RISK)))
    d = pd.DataFrame(out)
    d['estimator'] = pd.Categorical(d.estimator, ORDER, ordered=True)
    d = d.sort_values(['anchor', 'estimator', 'trial'])
    d.to_csv(os.path.join(src, 'e_estimators_summary.csv'), index=False)
    with pd.option_context('display.width', 200, 'display.float_format', '{:.2f}'.format):
        for col in ('share', 'wins', 'capture', 'rho'):
            print(f'\n== {col} by estimator and trial size, K = 20% ==')
            print(d.pivot_table(index=['anchor', 'trial'], columns='estimator', values=col, observed=True).to_string())
        print('\n== better risk list, share of the perfect list ==')
        print(d.groupby(['anchor', 'trial']).risk_share.first().to_string())
        print('\n== first trial size with a share 3 points above the better risk list ==')
        for (a, e), s in d[d.anchor != 'Cortez & Silva'].groupby(['anchor', 'estimator'], observed=True):
            clear = s[s.share > s.risk_share + 0.03].trial
            print(f'{a:9s} {e:14s} {int(clear.min()) if len(clear) else "none"}')


if __name__ == '__main__':
    main()
