# Explaining Risk Is Not Prescribing Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24893892.svg)](https://doi.org/10.5281/zenodo.24893892)

Code and frozen outputs for the paper

> Medeiros, B. R., & Paraiso, E. C. (2027). Explaining Risk Is Not Prescribing Support: What an Explained Early
> Warning Model Cannot Tell Educators. *Journal of Learning Analytics*, LAK27 special section.

## The question

Early warning systems rank students by their risk of failing, and explainable AI shows why each student was
flagged. Teachers and institutions often read that explanation as advice: which students to support, and what to
change for them. This study asks whether an explanation of risk can carry that advice.

A risk model learns each student's outcome without support. It never sees the outcome the same student would have
with support. Crossing the two outcomes gives four response types.

![The four response types, what a risk model sees, and what a decision about support needs](outputs/figures/fig1_concept.png)

Helped students and students who fail either way look the same to a risk model, so they get the same risk score
and the same explanation. A decision about support needs to tell them apart.

## What the paper finds

The study simulates 4,500 scenarios on three real datasets, two Portuguese secondary schools, the Open University
and the ASSISTments platform. The students, their features and their outcomes without support are real. Only their
response to support is simulated, so we know which students support would help.

- **Targeting.** When support reaches one student in five, a risk ranking reaches a third to a half of the students
  support would help, against one in five at random. Pooled over three response patterns, it delivers less than
  half the benefit of a ranking that knows each student's response.
- **Explanation.** A student's explanation of risk gives no sign of whether its top feature changes how much
  support helps that student. The same explanation method, applied to a response model estimated from a randomized
  trial, usually finds such features on the two large datasets.
- **Trial size.** With a trial of 357 students, the response ranking falls below the risk ranking on every dataset.
  It overtakes the risk ranking clearly only with trials of thousands of students.
- **Real experiments.** In 38 comparisons from 27 real randomized experiments on ASSISTments E-TRIALS, neither
  ranking gains much over random selection.

The size of the simulated effects depends on the assumed responses. The paper explains what each result shows and
what it does not, and it reports a comparison only when its direction holds under all three response patterns.

## How the study works

![The study design](outputs/figures/fig_design.png)

The risk side is fixed for each dataset: a logistic and a boosting risk model and their explanations, fitted once. Each scenario then draws a
response for every student and runs a randomized trial of the support. A response model is estimated from the
trial, and lists of students chosen by risk, by estimated response and at random are scored against the known
response.

## Reproduce the studies

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 and the exact package versions in `uv.lock`.

### 1. Get the data

```
uv run python src/fetch_cortez.py     # Cortez and Silva (2008), UCI, CC BY 4.0
uv run python src/fetch_oulad.py      # OULAD (Kuzilek et al., 2017), UCI, CC BY 4.0, 47 MB
uv run python src/fetch_etrials.py    # ASSISTments E-TRIALS (Prihar et al., 2022), OSF
```

Each script checks the files against the SHA-256 hashes of the copies this study used and stops if they differ.
The data go to `data/`, which git ignores. The ASSISTments terms of use do not allow redistribution, so this
repository holds only statistics computed from those data, never the data themselves.

### 2. Try a small run first

```
uv run python src/run_matrix.py --pilot
```

The pilot runs 20 scenarios per response pattern and writes to `outputs/pilot/`. Its rows equal the first 20
scenarios of each pattern in the full run exactly, which we checked running the pilot with 6 jobs against the 18
of the frozen run.

### 3. Run the studies in order

```
uv run python src/run_matrix.py           # main simulation -> m_worlds.csv, m_risk_pipeline.json
uv run python src/lever_top1.py           # explanation measure -> m_lever_top1.csv
uv run python src/run_trial_size.py       # trial size -> t_trial_size.csv
uv run python src/trial_size_summary.py   # -> t_trial_size_summary.csv
uv run python src/run_estimators.py       # six estimators -> e_estimators.csv
uv run python src/estimators_summary.py   # -> e_estimators_summary.csv
uv run python src/run_audit.py            # audit of real experiments -> a1_pairs.csv, real_matrix.csv and more
uv run python src/pool_random_effects.py  # -> a1_pooled_re.json
```

### 4. Compare with the frozen results

The runs overwrite the files in `outputs/`, so `git diff` shows any difference from the results the paper reports.
Every scenario has its own fixed seed, so the number of parallel jobs, which you can set with the environment
variable `LAK_JOBS`, does not change the results; the default is the number of processors. On an 18-core
workstation the estimator study took about two hours and the audit about 20 minutes; the other runs were not timed.

## Rebuild the tables and figures only

Every number, table and figure in the paper comes from the files in `outputs/`. Rebuilding the tables and figures
from them takes about a minute and needs no data.

```
uv run python src/paper_tables.py     # Tables 1 and 2 -> outputs/tables/
uv run python src/figures_paper.py    # Figures 1 to 6 -> outputs/figures/
```

The tables match the paper's digit for digit and the figures match pixel for pixel.

## Where each result comes from

| In the paper | Output file | Made by |
|---|---|---|
| Figure 1, the four response types | none, a diagram | `figures_paper.py` |
| Figure 2, the study design | none, a diagram | `figures_paper.py` |
| Figure 3, what each list achieves | `m_worlds.csv`, `m_risk_pipeline.json` | `run_matrix.py` |
| Table 1, net gain | `m_worlds.csv` | `run_matrix.py` |
| Table 2, results by response pattern | `m_worlds.csv` | `run_matrix.py` |
| Figure 4, the explanation measure | `m_lever_top1.csv` | `lever_top1.py`, from `m_worlds.csv` |
| Figure 5, trial size | `t_trial_size_summary.csv` | `run_trial_size.py`, then `trial_size_summary.py` |
| RQ3, six estimators | `e_estimators_summary.csv` | `run_estimators.py`, then `estimators_summary.py` |
| Figure 6 and RQ4, the audit of real experiments | `a1_pooled_re.json`, `a1_pairs.csv` | `run_audit.py`, then `pool_random_effects.py` |
| Datasets, AUCs, explanations of risk | `m_risk_pipeline.json`, `m_run_log.txt` | `run_matrix.py` |

## Names in the code

The code uses the working names of the study. The paper uses plainer ones.

| Code | Paper |
|---|---|
| study M, `m_*` | the main simulation, 4,500 scenarios |
| study T, `t_*` | the trial size runs |
| study E, `e_*` | the comparison of six estimators |
| audit A1, `a1_*` | the audit of real E-TRIALS experiments |
| anchor | dataset |
| world | scenario |
| family `F1 sparse`, `F2 threshold`, `F3 informed` | the sparse, threshold and informed response patterns |
| `white-box`, `black-box` | the logistic and boosting risk models |
| `response-t-logit`, `response-t-boost` | the logistic and boosting response lists, from T-learners |
| `oracle` | the perfect list |
| persuadable, do-not-disturb, lost cause, sure thing | helped, harmed, fails either way, passes either way |
| lever | a feature that moderates the response to support |
| `K=20%`, `K=failure rate` | the two budgets |

## Files

- `src/anchors.py` loads the three datasets: the features, the outcome without support and the candidate moderators.
- `src/worlds.py` draws a scenario: the response score, the response and each student's response type.
- `src/run_matrix.py` fits the risk models and their explanations once per dataset, then runs every scenario:
  the simulated trial, the T-learner response models, the lists and their measures.
- `src/local_explain.py` scores the explanation of each student: whether its top feature is a true moderator,
  and two stricter measures from the true response of the scenario.
- `src/audit.py` and `src/run_audit.py` run the audit on the E-TRIALS experiments; `src/pool_random_effects.py`
  pools the experiments with random-effects weights.
- The other scripts summarize outputs, draw the figures and write the tables.

## Archive

Version 1.0.0, the version the paper reports, is archived on Zenodo at https://doi.org/10.5281/zenodo.24893892. The DOI https://doi.org/10.5281/zenodo.24893891 always points to the latest version.

## License

The code is under the MIT license, in `LICENSE`. The files in `outputs/` are under CC BY 4.0, in
`outputs/LICENSE`. The datasets keep their own licenses and terms.

## Citation

Please cite the paper. `CITATION.cff` holds the details, and GitHub shows them under Cite this repository.
