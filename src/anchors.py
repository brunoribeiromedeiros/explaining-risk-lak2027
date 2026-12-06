# The three anchors of study M: real students, real risk features and
# a real outcome without support. Each loader returns an Anchor; nothing here depends on any response world.
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')


@dataclass
class Anchor:
    name: str
    X: pd.DataFrame          # risk features, float, NaN allowed
    y0: np.ndarray           # 1 = success without support, 0 = failure
    moderators: list         # candidate moderators, a subset of X's columns
    achievement: str         # prior achievement column; higher means stronger prior achievement
    achievement_sign: float  # +1 if the column rises with achievement, -1 if it falls


def _cortez_frame():
    df = pd.read_csv(os.path.join(DATA, 'cortez', 'student-mat.csv'), sep=';')
    return df[df['G3'] > 0].reset_index(drop=True)


def cortez():
    """All 30 attributes of the mathematics file except the period grades G1 and G2: numeric attributes as they are,
    yes or no attributes as one column each, and the four nominal attributes as one column per value."""
    df = _cortez_frame()
    numeric = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 'famrel', 'freetime', 'goout', 'Dalc',
               'Walc', 'health', 'absences']
    binary = ['school', 'sex', 'address', 'famsize', 'Pstatus', 'schoolsup', 'famsup', 'paid', 'activities', 'nursery',
              'higher', 'internet', 'romantic']
    nominal = ['Mjob', 'Fjob', 'reason', 'guardian']
    X = df[numeric].astype(float)
    for c in binary:
        X[c] = pd.Categorical(df[c]).codes.astype(float)
    for c in nominal:
        for v in sorted(df[c].unique()):
            X[f'{c}_{v}'] = (df[c] == v).astype(float)
    assert len(numeric) + len(binary) + len(nominal) == 30 and X.shape == (357, 43)
    return Anchor('Cortez & Silva', X, (df['G3'] >= 10).to_numpy(int), list(X.columns), 'failures', -1.0)


def cortez_six():
    """The six features of an earlier version of the study; the runs of the paper do not use them."""
    df = _cortez_frame()
    df['ParentsEdu'] = df[['Medu', 'Fedu']].max(axis=1)
    for c in ('school', 'higher'):
        df[c] = pd.Categorical(df[c]).codes
    feats = ['failures', 'ParentsEdu', 'higher', 'school', 'studytime', 'absences']
    return Anchor('Cortez & Silva', df[feats].astype(float), (df['G3'] >= 10).to_numpy(int), feats, 'failures', -1.0)


def oulad():
    d = os.path.join(DATA, 'oulad')
    key = ['code_module', 'code_presentation', 'id_student']
    info = pd.read_csv(os.path.join(d, 'studentInfo.csv'), na_values='?')
    reg = pd.read_csv(os.path.join(d, 'studentRegistration.csv'), na_values='?')
    s = info.merge(reg, on=key)
    s = s[~(s['date_unregistration'] <= 60)].reset_index(drop=True)

    vle = pd.read_csv(os.path.join(d, 'studentVle.csv'), usecols=key + ['date', 'sum_click'],
                      dtype={'id_student': 'int64', 'date': 'int32', 'sum_click': 'int32'})
    vle = vle[vle['date'] <= 56]
    clicks = vle.groupby(key).agg(clicks=('sum_click', 'sum'), active_days=('date', 'nunique'))

    assess = pd.read_csv(os.path.join(d, 'assessments.csv'), na_values='?')
    due = assess[(assess['assessment_type'] != 'Exam') & (assess['date'] <= 56)]
    n_due = due.groupby(['code_module', 'code_presentation']).size().rename('n_due')
    sa = pd.read_csv(os.path.join(d, 'studentAssessment.csv'), na_values='?')
    sa = sa.merge(due[['id_assessment', 'code_module', 'code_presentation']], on='id_assessment')
    early = sa.groupby(key).agg(early_score=('score', 'mean'), early_submitted=('score', 'size'))

    s = s.merge(clicks, on=key, how='left').merge(early, on=key, how='left').merge(n_due, on=['code_module', 'code_presentation'], how='left')
    s['clicks'] = s['clicks'].fillna(0)
    s['active_days'] = s['active_days'].fillna(0)
    s['early_submitted'] = s['early_submitted'].fillna(0)
    s['early_submit_share'] = np.where(s['n_due'] > 0, s['early_submitted'] / s['n_due'], np.nan)

    X = pd.DataFrame({
        'gender_male': (s['gender'] == 'M').astype(float),
        'age_band': s['age_band'].map({'0-35': 0, '35-55': 1, '55<=': 2}).astype(float),
        'highest_education': s['highest_education'].map({'No Formal quals': 0, 'Lower Than A Level': 1, 'A Level or Equivalent': 2,
                                                         'HE Qualification': 3, 'Post Graduate Qualification': 4}).astype(float),
        'imd_band': s['imd_band'].map({f'{10 * i}-{10 * i + 10}%': i for i in range(10)} | {'10-20': 1, '90-100%': 9}).astype(float),
        'disability': (s['disability'] == 'Y').astype(float),
        'num_of_prev_attempts': s['num_of_prev_attempts'].astype(float),
        'studied_credits': s['studied_credits'].astype(float),
        'date_registration': s['date_registration'].astype(float),
        'log_clicks': np.log1p(s['clicks'].astype(float)),
        'active_days': s['active_days'].astype(float),
        'early_score': s['early_score'].astype(float),
        'early_submit_share': s['early_submit_share'].astype(float),
        'presentation_B': s['code_presentation'].str.endswith('B').astype(float),
    })
    for m in sorted(s['code_module'].unique()):
        X[f'module_{m}'] = (s['code_module'] == m).astype(float)
    y0 = s['final_result'].isin(['Pass', 'Distinction']).to_numpy(int)
    mods = ['gender_male', 'age_band', 'highest_education', 'imd_band', 'disability', 'num_of_prev_attempts',
            'studied_credits', 'log_clicks', 'active_days', 'early_score']
    return Anchor('OULAD', X, y0, mods, 'early_score', 1.0)


def etrials():
    e = pd.read_csv(os.path.join(DATA, 'etrials', 'processed_experiment_data.csv'))
    c = e[e['condition'] == 0].sort_values(['student_id', 'experiment_id']).drop_duplicates('student_id').reset_index(drop=True)
    c['opportunity_zone'] = (c['opportunity_zone'] == 'Yes').astype(float)
    cols = [k for k in c.columns if k.startswith(('student_prior', 'no_student_prior', 'class_', 'no_class_prior'))] + [
        'teacher_account_age_in_days', 'opportunity_zone']
    mods = [k for k in cols if k.startswith('student_prior')] + ['opportunity_zone']
    return Anchor('E-TRIALS', c[cols].astype(float), c['assignment_completed'].to_numpy(int), mods,
                  'student_prior_average_correctness', 1.0)


ANCHORS = (cortez, oulad, etrials)
