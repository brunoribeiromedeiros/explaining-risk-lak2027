# Study T summary: for each anchor and trial size, the median capture of the response lists, their median net gain as
# a share of the perfect list's, the share of explained students whose response explanation puts a true moderator
# first, top1, with its chance level (defined as in lever_top1.py), the same for the explanation of the whole list,
# top1_list, the mean number of true moderators in its top three against chance, and
# the median Spearman correlation of the estimate with the true response, and the share of worlds in which a response
# list has a higher net gain than both risk lists in the same world. Rows for the full-size trial of every anchor,
# and for the risk lists, come from the frozen m_worlds.csv. Run from the repository root:
#   uv run python src/trial_size_summary.py
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchors as A  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'outputs')
RESP = ('response-t-boost', 'response-t-logit')
RISK = ('white-box', 'black-box')


def rows_for(s, anchor, trial, family, cand, risk=None):
    orc = s['oracle_net_gain'].median()
    n_mod = s['moderators'].str.split('|').str.len()
    share = n_mod / len(cand)
    top = s['response-explanation_top3'].str.split('|').str[0]
    r = dict(anchor=anchor, trial=trial, family=family, worlds=len(s),
             top1=s['response-explanation_local_top1_is_moderator'].mean(),
             top1_chance=s['response-explanation_local_top1_chance'].mean(),
             top1_main=s['response-explanation_local_truetop_hit'].mean(),
             top1_main_chance=s['response-explanation_local_truetop_chance'].mean(),
             top1_list=s['response-explanation_top1_is_moderator'].astype(bool).mean(),
             top1_list_chance=float(np.where(top.isin(cand), share, 0).mean()),
             top3=s['response-explanation_top3_moderators'].mean(),
             top3_chance=s['response-explanation_top3_chance'].mean(),
             rho_boost=s['estimation_boost'].median(), rho_logit=s['estimation_logit'].median())
    for l in RESP:
        r[f'{l}_capture'] = s[f'{l}_capture'].median()
        r[f'{l}_share'] = s[f'{l}_net_gain'].median() / orc
    for l in RISK if risk is not None else ():
        r[f'{l}_capture'] = risk[f'{l}_capture'].median()
        r[f'{l}_share'] = risk[f'{l}_net_gain'].median() / orc
    if risk is not None:
        j = s[['family', 'world'] + [f'{l}_net_gain' for l in RESP]].merge(
            risk[['family', 'world'] + [f'{l}_net_gain' for l in RISK]].rename(columns=lambda c: 'risk_' + c if c.endswith('_net_gain') else c),
            on=['family', 'world'])
        assert len(j) == len(s), 'the risk lists must come from the same worlds'
        best_risk = j[[f'risk_{l}_net_gain' for l in RISK]].max(axis=1)
        for l in RESP:
            r[f'{l}_wins'] = (j[f'{l}_net_gain'] > best_risk).mean()
    return r


def main():
    src = os.path.join(OUT, 'pilot') if '--pilot' in sys.argv else OUT
    t = pd.read_csv(os.path.join(src, 't_trial_size.csv'))
    m = pd.read_csv(os.path.join(OUT, 'm_worlds.csv'))
    t, m = t[t.budget == 'K=20%'], m[m.budget == 'K=20%']
    cands = {a.name: set(a.moderators) for a in (loader() for loader in A.ANCHORS)}
    out = []
    for anchor, cand in cands.items():
        full = m[m.anchor == anchor]
        groups = [(size, s) for size, s in t[t.anchor == anchor].groupby('trial')] + [('all', full)]
        for size, s in groups:
            for fam, sf in [('all', s)] + list(s.groupby('family', sort=False)):
                risk = full.merge(sf[['family', 'world']], on=['family', 'world'])
                assert len(risk) == len(sf), 'the risk lists must come from the same worlds'
                out.append(rows_for(sf, anchor, size, fam, cand, risk))
    d = pd.DataFrame(out)
    t_needs = {'response-explanation_top3_moderators', 'response-explanation_top3_chance', 'response-explanation_local_top1_is_moderator'}
    assert t_needs <= set(t.columns)
    d.to_csv(os.path.join(src, 't_trial_size_summary.csv'), index=False)
    cols = ['anchor', 'trial', 'worlds', 'response-t-boost_capture', 'response-t-logit_capture', 'white-box_capture',
            'black-box_capture', 'response-t-boost_share', 'response-t-logit_share', 'white-box_share', 'black-box_share',
            'top1', 'top1_chance', 'top3', 'top3_chance', 'rho_boost', 'rho_logit', 'response-t-boost_wins', 'response-t-logit_wins']
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.float_format', '{:.2f}'.format):
        print(d[d.family == 'all'][cols].to_string(index=False))
        print('\nBy pattern, top feature a true moderator against chance, and boosting share of the perfect list:')
        print(d[d.family != 'all'][['anchor', 'trial', 'family', 'top1', 'top1_chance', 'response-t-boost_share',
                                    'response-t-logit_share', 'white-box_share']].to_string(index=False))


if __name__ == '__main__':
    main()
