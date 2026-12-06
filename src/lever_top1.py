# Figure 3 data: for each anchor and response family, how often an explanation names a true moderator. The main
# measure reads each explained student's explanation: the share of students whose largest attribution is a true
# moderator, averaged over worlds, for the logistic and boosting risk explanations and for the explanation of estimated
# response. Its chance level is the share of the world's moderators among the candidates, times the share of students
# whose top feature is a candidate. The stricter measure, main, counts only students whose expected effect moves with
# the response score and asks whether the top feature is the one that moves it most. The list columns repeat the
# measure for the explanation of the whole list, the mean |attribution| over students. Reads m_worlds.csv and
# m_risk_pipeline.json; loads the anchors only for their candidate lists. Run from the repository root:
#   uv run python src/lever_top1.py
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import anchors as A  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'outputs')


def main():
    m = pd.read_csv(os.path.join(OUT, 'm_worlds.csv'))
    k = m[m.budget == 'K=20%']
    with open(os.path.join(OUT, 'm_risk_pipeline.json')) as fh:
        pipe = json.load(fh)
    rows = []
    for loader in A.ANCHORS:
        a = loader()
        cand = set(a.moderators)
        imp = pipe[a.name]['importance']['white-box']
        risk_top = max(imp, key=imp.get)
        shares = pipe[a.name]['white-box_local_top1_shares']
        modal = max(shares, key=shares.get)
        for fam, s in k[k.anchor == a.name].groupby('family', sort=False):
            share = s.n_moderators / len(cand)
            resp_top = s['response-explanation_top3'].str.split('|').str[0]
            mean = lambda c: round(float(s[c].mean()), 4)
            row = dict(anchor=a.name, family=fam, worlds=len(s), risk_top_feature=risk_top,
                       risk_modal_student_top=modal, risk_modal_student_share=round(shares[modal], 4))
            for key, e in (('risk', 'white-box'), ('risk_boost', 'black-box'), ('response', 'response-explanation')):
                row[key] = mean(f'{e}_local_top1_is_moderator')
                row[f'{key}_chance'] = mean(f'{e}_local_top1_chance')
                row[f'{key}_main'] = mean(f'{e}_local_truetop_hit')
                row[f'{key}_main_chance'] = mean(f'{e}_local_truetop_chance')
            row.update(list_risk=mean('white-box_top1_is_moderator'),
                       list_risk_chance=round(float(share.mean()) if risk_top in cand else 0.0, 4),
                       list_response=mean('response-explanation_top1_is_moderator'),
                       list_response_chance=round(float(np.where(resp_top.isin(cand), share, 0).mean()), 4))
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, 'm_lever_top1.csv'), index=False)
    print(d.to_string(index=False))


if __name__ == '__main__':
    main()
