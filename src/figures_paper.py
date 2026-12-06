# Static paper figures of the paper, sized for the JLA text width of 500.5 pt (6.95 in).
# Vector PDF with embedded TrueType fonts, Times to match the body text. Figure 2, the study design, is a diagram.
# Figure 4 reads outputs/m_lever_top1.csv, written by src/lever_top1.py, and Figure 5 reads
# outputs/t_trial_size_summary.csv. Run from the repository root:
#   uv run python src/figures_paper.py
# The earlier composition bars, E-TRIALS forest plot and net gain ranges are in git history before that date.
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, '..', 'outputs')
OUT = os.path.join(EXP, 'figures')
WIDTH = 500.484 / 72  # JLA \textwidth in inches
# Keys match the columns of the frozen m_worlds.csv, which use the marketing names; the paper and the figures use
# neutral names that say what support does to the outcome.
TYPES = ('persuadable', 'lost cause', 'sure thing', 'sleeping dog')
LABEL = {'persuadable': 'helped', 'lost cause': 'fails either way', 'sure thing': 'passes either way',
         'sleeping dog': 'harmed'}
# Helped and harmed in color, the two types support does not change in the greys of panel b of Figure 1, so the
# types separate by lightness in grayscale and every cell is labeled.
TYPE_COLOR = {'persuadable': '#1b7837', 'lost cause': '#8f8f8f', 'sure thing': '#c4c4c4', 'sleeping dog': '#bb5566'}
# The two risk models and the boosting T-learner, named as in Table 1.
LISTS = (('random', 'random'), ('white-box', 'risk, logistic'), ('black-box', 'risk, boosting'),
         ('response-t-boost', 'response, boosting'), ('oracle', 'perfect list'))
INK, MUTED, NEUTRAL = '#1d2320', '#5b6660', '#d9ddd7'
FAMILIES = {'F1 sparse': 'sparse', 'F2 threshold': 'threshold', 'F3 informed': 'informed'}

plt.rcParams.update({
    'pdf.fonttype': 42, 'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Nimbus Roman', 'DejaVu Serif'],
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 200, 'mathtext.fontset': 'stix',
})


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    fig.savefig(path.replace('.pdf', '.png'))
    plt.close(fig)
    print(f'figure: {os.path.relpath(path)}')


def anchor_title(a, pipe=None):
    name = a.replace('&', 'and')
    return f'{name}, N = {pipe[a]["n"]:,}' if pipe else name


# Figure 1: three matrices of the same size and position. Rows are the outcome without support and columns the
# outcome with support, both fails then passes, so the rows of panel b are the rows of panel a.
RISK_HIGH, RISK_LOW = '#3b4440', '#cfd4d1'


def _cell(ax, x, y, w, h, color, text, ink='white', size=7, bold=True):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor='white', linewidth=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', color=ink, fontsize=size,
            fontweight='bold' if bold else 'normal', linespacing=1.15)


def _column_labels(ax, x0, top, cw, second=('fails', 'passes'), italic=False):
    ax.text(x0 + cw, top + 0.2, 'with support', ha='center', va='bottom', fontsize=7, color=MUTED)
    if isinstance(second, str):
        ax.text(x0 + cw, top + 0.05, second, ha='center', va='bottom', fontsize=6.8, color=MUTED,
                style='italic' if italic else 'normal')
    else:
        for c, t in enumerate(second):
            ax.text(x0 + (c + 0.5) * cw, top + 0.05, t, ha='center', va='bottom', fontsize=6.8, color=MUTED)


def concept():
    """Figure 1: the four response types, what a risk model and its explanation see, and what a decision about
    support needs."""
    H = 1.9
    fig, ax = plt.subplots(figsize=(WIDTH, H))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, H)
    ax.axis('off')
    cw = ch = 0.6  # square cells, so each matrix is square
    y0 = 0.3
    top = y0 + 2 * ch
    x0, x1, x2 = (c - cw for c in (1.2, 3.55, 5.85))  # centers chosen so the titles below do not overlap
    # a: the four response types
    _cell(ax, x0, y0 + ch, cw, ch, TYPE_COLOR['lost cause'], 'fails\neither way')
    _cell(ax, x0 + cw, y0 + ch, cw, ch, TYPE_COLOR['persuadable'], 'helped')
    _cell(ax, x0, y0, cw, ch, TYPE_COLOR['sleeping dog'], 'harmed')
    _cell(ax, x0 + cw, y0, cw, ch, TYPE_COLOR['sure thing'], 'passes\neither way', ink=INK)
    _column_labels(ax, x0, top, cw)
    ax.text(x0 - 0.42, y0 + ch, 'without support', ha='center', va='center', fontsize=7, color=MUTED, rotation=90)
    for r, t in enumerate(('fails', 'passes')):
        ax.text(x0 - 0.06, y0 + (1.5 - r) * ch, t, ha='right', va='center', fontsize=6.8, color=MUTED)
    # b: a risk model learns the rows only, so helped students and students who fail either way look alike
    _cell(ax, x1, y0 + ch, 2 * cw, ch, RISK_HIGH, 'fails without support\nsame risk,\nsame explanation', size=6.8)
    _cell(ax, x1, y0, 2 * cw, ch, RISK_LOW, 'passes without support', ink=INK, size=6.8)
    _column_labels(ax, x1, top, cw, 'never observed', italic=True)
    # c: a decision about support needs the change between the two outcomes
    _cell(ax, x2, y0 + ch, cw, ch, NEUTRAL, 'no change', ink=INK, size=6.8, bold=False)
    _cell(ax, x2 + cw, y0 + ch, cw, ch, TYPE_COLOR['persuadable'], 'support\nhelps')
    _cell(ax, x2, y0, cw, ch, TYPE_COLOR['sleeping dog'], 'support\nharms')
    _cell(ax, x2 + cw, y0, cw, ch, NEUTRAL, 'no change', ink=INK, size=6.8, bold=False)
    _column_labels(ax, x2, top, cw)
    for x, t in ((x0, 'a. Four response types'), (x1, 'b. What a risk model and its explanation see'),
                 (x2, 'c. What a decision about support needs')):
        ax.text(x + cw, 0.05, t, ha='center', va='bottom', fontsize=8, fontweight='bold', color=INK)
    for xa, xb in ((x0 + 2 * cw, x1), (x1 + 2 * cw, x2)):
        ax.add_patch(FancyArrowPatch((xa + 0.15, y0 + ch), (xb - 0.15, y0 + ch), arrowstyle='-|>',
                                     mutation_scale=9, color=MUTED, linewidth=0.9))
    return fig


def reach(k, pipe):
    """Figure 3: what each list achieves at K = 20%, as a percent of the perfect list, one panel per dataset.

    The dark bar is the median net gain as a share of the perfect list's median net gain; the light bar of the same
    color is the median capture, the share of all helped students the list reaches. Color marks the kind of list,
    following the other figures: grey for random, ink for risk, blue for response and dark red for the perfect list,
    which only the simulation can build. The two bars of a list differ in lightness, so the figure reads in grayscale.
    """
    fam = {'random': ('#9aa19e', '#e6e8e6'), 'risk': (INK, '#d2d4d3'), 'response': ('#004488', '#ccdaeb'),
           'perfect': ('#994455', '#eed9de')}
    lists = (('random', 'random', 'random'), ('white-box', 'risk, logistic', 'risk'),
             ('black-box', 'risk, boosting', 'risk'), ('response-t-logit', 'response, logistic', 'response'),
             ('response-t-boost', 'response, boosting', 'response'), ('oracle', 'perfect list', 'perfect'))
    y = np.array([5.9, 4.6, 3.8, 2.5, 1.7, 0.4])  # gaps between random, the risk lists, the response lists, perfect
    bh = 0.32
    anchors = list(dict.fromkeys(k.anchor))
    fig, axes = plt.subplots(1, len(anchors), figsize=(WIDTH, 2.4), layout='constrained', sharey=True)
    for ax, a in zip(axes, anchors):
        s = k[k.anchor == a]
        base = s.oracle_net_gain.median()
        for yy, (c, _, f) in zip(y, lists):
            dark, light = fam[f]
            share, cap = s[f'{c}_net_gain'].median() / base, s[f'{c}_capture'].median()
            ax.barh(yy + bh / 2, share, height=bh, color=dark, edgecolor=dark, linewidth=0.6)
            ax.barh(yy - bh / 2, cap, height=bh, facecolor=light, edgecolor=dark, linewidth=0.6)
            for v, off in ((share, bh / 2), (cap, -bh / 2)):
                ax.text(v + 0.025, yy + off, f'{v * 100:.0f}', ha='left', va='center', fontsize=6.8, color=INK)
        ax.set_xlim(0, 1.13)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(['0', '25', '50', '75', '100'])
        ax.grid(axis='x', color='#e4e4e4', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_yticks(y)
        ax.set_yticklabels([lab for _, lab, _ in lists])
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        ax.set_ylim(-0.05, 6.45)
        ax.set_title(anchor_title(a, pipe), fontsize=8)
    axes[len(axes) // 2].set_xlabel('percent of the perfect list')
    handles = [Rectangle((0, 0), 1, 1, facecolor=MUTED, edgecolor=MUTED),
               Rectangle((0, 0), 1, 1, facecolor='#d2d4d3', edgecolor=MUTED, linewidth=0.6)]
    fig.legend(handles, ['net gain, share of the perfect list', 'capture, share of all helped students reached'],
               loc='outside upper center', ncol=2, frameon=False, handlelength=1.4, columnspacing=2.0)
    return fig


def lever(d, pipe):
    """Figure 4: how far each explanation's top feature for a single student beats chance at being a true moderator,
    averaged over the explained students of each world, one panel per
    dataset and one row per response pattern.

    Drawn as a distance from chance rather than as a raw share, because the chance level differs by anchor, by
    family and between the two explanations. The two explanations differ in shape and lightness as well as color,
    so the figure reads in grayscale. The raw shares stay in the text.
    """
    risk_c, resp_c, resp_edge = INK, '#6699cc', '#004488'  # Paul Tol's medium-contrast blues for the response
    anchors = list(dict.fromkeys(d.anchor))
    fig, axes = plt.subplots(1, len(anchors), figsize=(WIDTH, 1.75), layout='constrained', sharey=True)
    for ax, a in zip(axes, anchors):
        s = d[d.anchor == a].reset_index(drop=True)
        ys = list(range(len(s) - 1, -1, -1))
        for yy, (_, r) in zip(ys, s.iterrows()):
            lo, hi = (r.risk - r.risk_chance) * 100, (r.response - r.response_chance) * 100
            ax.plot([lo, hi], [yy, yy], color='#b9bdba', linewidth=1.0, zorder=1)
            ax.scatter(lo, yy, s=24, marker='o', color=risk_c, zorder=4, linewidths=0)
            ax.scatter(hi, yy, s=30, marker='D', facecolor=resp_c, edgecolor=resp_edge, linewidths=0.8, zorder=3)
        ax.axvline(0, color=INK, linewidth=0.8, zorder=2)
        ax.set_xlim(-22, 84)
        ax.set_xticks([0, 20, 40, 60, 80])
        ax.grid(axis='x', color='#e4e4e4', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.6, len(s) - 0.4)
        ax.set_yticks(ys)
        ax.set_yticklabels([FAMILIES[f] for f in s.family])
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        ax.set_title(f'{anchor_title(a)}, N = {pipe[a]["n"]:,}', fontsize=8)
    axes[len(axes) // 2].set_xlabel("a student's top feature is a true moderator: percentage points above chance")
    handles = [plt.Line2D([], [], marker='o', linestyle='', color=risk_c, markersize=5),
               plt.Line2D([], [], marker='D', linestyle='', markerfacecolor=resp_c, markeredgecolor=resp_edge,
                          markersize=5)]
    fig.legend(handles, ['explanation of risk, logistic', 'explanation of estimated response, boosting'],
               loc='outside upper center', ncol=2, frameon=False, handletextpad=0.4, columnspacing=2.0)
    return fig


def trial_size(d, pipe):
    """Figure 5: the response lists and their explanation against the size of the trial.

    Reads t_trial_size_summary.csv, over all patterns. The risk lists do not depend on the trial, so they are drawn as
    a band between the two risk models, with a dashed line 3 points above the better one; a ring marks the first
    trial size at which a response list passes that line, a clear pass. Colors follow the other figures: ink for
    risk, blue for response, grey for chance. The last point of each line is the trial on every student, from study M.
    """
    d = d[d.family == 'all']
    anchors = ('OULAD', 'E-TRIALS')
    resp = (('response-t-logit', 'response, logistic', dict(color='#004488', marker='s', linestyle='--',
                                                             markerfacecolor='#004488')),
            ('response-t-boost', 'response, boosting', dict(color='#004488', marker='o', linestyle='-',
                                                             markerfacecolor='#6699cc')))
    fig, axes = plt.subplots(2, len(anchors), figsize=(WIDTH, 3.9), layout='constrained', sharex='col')
    for j, a in enumerate(anchors):
        s = d[d.anchor == a].copy()
        n = pipe[a]['n']
        s['x'] = s.trial.replace('all', str(n)).astype(int)
        s = s.sort_values('x')
        ax = axes[0, j]
        risk = s[['white-box_share', 'black-box_share']] * 100
        lo, hi = risk.min(axis=1), risk.max(axis=1)
        ax.fill_between(s.x, lo, hi, color='#d2d4d3', linewidth=0, zorder=1)
        ax.plot(s.x, hi, color=INK, linewidth=1.2, label='risk lists, both models', zorder=2)
        ax.plot(s.x, hi + 3, color=INK, linewidth=0.8, linestyle=(0, (3, 2)), label='3 points above the better risk list', zorder=2)
        for c, lab, st in resp:
            v = s[f'{c}_share'] * 100
            ax.plot(s.x, v, linewidth=1.2, markersize=3.5, markeredgecolor='#004488', label=lab, zorder=3, **st)
            passed = s.x[(v > hi + 3).to_numpy()]
            if len(passed):
                x0 = passed.iloc[0]
                ax.scatter(x0, v[s.x == x0].iloc[0], s=110, facecolor='none', edgecolor=INK, linewidths=0.9,
                           zorder=4)
        ax.scatter([], [], s=60, facecolor='none', edgecolor=INK, linewidths=0.9, label='first clear pass')
        ax.set_ylim(0, 80)
        ax.set_title(anchor_title(a, pipe), fontsize=8)
        ax = axes[1, j]
        ax.plot(s.x, s['top1'] * 100, color='#004488', marker='o', markerfacecolor='#6699cc', markersize=3.5,
                linewidth=1.2, label='explanation of the boosting response model')
        ax.plot(s.x, s['top1_chance'] * 100, color='#9aa19e', linestyle=':', linewidth=1.2, label='chance')
        ax.set_ylim(0, 100)
        ax.set_xscale('log')
        ax.set_xticks(list(s.x))
        ax.set_xticklabels([f'{x:,}' if t != 'all' else f'all\n{x:,}' for x, t in zip(s.x, s.trial)])
        ax.minorticks_off()
        ax.set_xlabel('students in the trial')
        for ax in axes[:, j]:
            ax.grid(axis='y', color='#e4e4e4', linewidth=0.5)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("share of the perfect list's\nmedian net gain (%)")
    axes[1, 0].set_ylabel('top feature is a true\nmoderator (% of students)')
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc='outside upper center', ncol=5, frameon=False, handlelength=1.8,
               columnspacing=1.6)
    axes[1, 0].legend(loc='upper left', frameon=False, handlelength=1.8)
    return fig


def audit(re_):
    """Figure 6: the pooled gain of each list over random selection in the E-TRIALS audit, in standard deviations of
    the learning measure, with Hartung and Knapp 95 percent intervals, one panel per budget. The last row is the
    response list minus the boosting risk list. Reads outputs/a1_pooled_re.json, all 27 experiments."""
    p = re_['pooled']['all']
    rows = (('risk list, boosting', 'gain_risk_a', dict(marker='o', facecolor=INK, edgecolor=INK)),
            ('risk list, linear', 'gain_risk_a_white', dict(marker='o', facecolor='white', edgecolor=INK)),
            ('response list', 'gain_response', dict(marker='D', facecolor='#6699cc', edgecolor='#004488')),
            ('response minus\nboosting risk list', 'gain_response_minus_risk_a',
             dict(marker='s', facecolor='#9aa19e', edgecolor=INK)))
    ys = [3.2, 2.2, 1.2, 0]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.55), layout='constrained', sharey=True)
    for ax, k in zip(axes, (10, 20, 30)):
        for yy, (_, key, m) in zip(ys, rows):
            e = p[f'{key}_{k}']
            ax.plot([e['ci_low'], e['ci_high']], [yy, yy], color=m['edgecolor'], linewidth=1.1, zorder=2,
                    solid_capstyle='butt')
            ax.scatter(e['estimate'], yy, s=26, linewidths=0.9, zorder=3, **m)
        ax.axvline(0, color=INK, linewidth=0.8, zorder=1)
        ax.axhline(0.6, color='#c9ccca', linewidth=0.6, zorder=0)
        ax.set_xlim(-0.045, 0.09)
        ax.set_xticks([-0.04, 0, 0.04, 0.08])
        ax.set_xticklabels(['\N{MINUS SIGN}0.04', '0', '0.04', '0.08'])
        ax.grid(axis='x', color='#e4e4e4', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.6, 3.8)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows])
        ax.tick_params(axis='y', length=0)
        ax.spines['left'].set_visible(False)
        ax.set_title(f'top {k} percent', fontsize=8)
    axes[1].set_xlabel('gain over random selection, in standard deviations of the learning measure')
    return fig


def design(real=INK, sim='#994455', sim_fill='#f3e1e6'):
    """Study design at a glance: what each part is and what it does. Two bands separate what is fitted once per
    dataset from what each scenario redraws. Real data and models have solid outlines; the simulated parts have dashed
    outlines and a tinted fill, and the dashed line carries the simulated truth to the scoring, so the figure also
    reads in grayscale. The one color is the dark red of Paul Tol's medium-contrast scheme, made for print."""
    H = 2.52
    fig, ax = plt.subplots(figsize=(WIDTH, H))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, H)
    ax.axis('off')
    w, h, g = 1.13, 0.62, 0.23
    c = [0.10 + i * (w + g) for i in range(4)]
    band_end = c[3] + w + 0.10
    sx, sw = band_end + 0.12, WIDTH - band_end - 0.14
    yt, yb = 1.62, 0.62
    dash = (0, (3, 1.6))
    for y0, y1, label in ((1.52, 2.50, 'Once per dataset'), (0.04, 1.42, 'In each scenario')):
        ax.add_patch(Rectangle((0, y0), band_end, y1 - y0, facecolor='#f0f0f0', edgecolor='none', zorder=0))
        ax.text(band_end - 0.10, y1 - 0.09, label, ha='right', va='center', fontsize=7.5, fontweight='bold',
                color=MUTED)

    def box(x, y, title, sub, simulated=False):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=sim_fill if simulated else 'white',
                               edgecolor=sim if simulated else real, linewidth=1.2,
                               linestyle=dash if simulated else '-', zorder=2))
        ax.text(x + w / 2, y + h - 0.14, title, ha='center', va='center', fontsize=8.5, fontweight='bold',
                color=INK, zorder=3)
        ax.text(x + w / 2, y + h - 0.25, sub, ha='center', va='top', fontsize=7, color=INK, linespacing=1.15,
                zorder=3)

    def arrow(p, q, color=MUTED, dashed=False, lw=0.9):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, color=color, linewidth=lw,
                                     linestyle=dash if dashed else '-', shrinkA=0, shrinkB=0, zorder=1))

    # key
    for i, (label, simulated) in enumerate((('real data or model', False), ('simulated', True))):
        x = 0.10 + i * 1.30
        ax.add_patch(Rectangle((x, 2.31), 0.20, 0.11, facecolor=sim_fill if simulated else 'white',
                               edgecolor=sim if simulated else real, linewidth=1.0,
                               linestyle=dash if simulated else '-', zorder=2))
        ax.text(x + 0.27, 2.365, label, ha='left', va='center', fontsize=7, color=INK)
    # once per dataset: the risk side
    box(c[0], yt, 'Real data', 'features, and the outcome\nwithout support')
    box(c[2], yt, 'Risk models', 'predict failure,\nlogistic and boosting')
    box(c[3], yt, 'Risk list', 'top 20% by risk,\nwith its explanation')
    arrow((c[0] + w, yt + h / 2), (c[2], yt + h / 2))
    ax.text((c[0] + w + c[2]) / 2, yt + h / 2 + 0.05, 'no response data', ha='center', va='bottom', fontsize=7,
            style='italic', color=INK)
    arrow((c[2] + w, yt + h / 2), (c[3], yt + h / 2))
    # in each scenario: the response side
    arrow((c[0] + w / 2, yt), (c[0] + w / 2, yb + h))
    ax.text(c[0] + w / 2 + 0.06, (yt + yb + h) / 2, 'same students', ha='left', va='center', fontsize=7,
            style='italic', color=INK)
    box(c[0], yb, 'True response', "each student's type\nand the moderators", simulated=True)
    box(c[1], yb, 'Trial', 'half get support,\n357 to all students', simulated=True)
    box(c[2], yb, 'Response model', 'fitted to the trial,\nT-learner and others')
    box(c[3], yb, 'Response list', 'top 20% by response,\nwith its explanation')
    for i in range(3):
        arrow((c[i] + w, yb + h / 2), (c[i + 1], yb + h / 2))
    # the truth, known only inside the simulation
    yd = 0.26
    ax.plot([c[0] + w / 2, c[0] + w / 2, sx - 0.3], [yb, yd, yd], color=sim, linewidth=1.2, linestyle=dash,
            zorder=1)
    arrow((sx - 0.3, yd), (sx, yd), color=sim, dashed=True, lw=1.2)
    ax.text(band_end - 0.04, yd + 0.05, 'true types and moderators', ha='right', va='bottom', fontsize=7,
            style='italic', color=INK)
    # scoring
    sy0, sy1 = 0.04, 2.50
    ax.add_patch(Rectangle((sx, sy0), sw, sy1 - sy0, facecolor='white', edgecolor=INK, linewidth=1.4, zorder=2))
    ax.text(sx + sw / 2, sy1 - 0.17, 'Scoring', ha='center', va='center', fontsize=8.5, fontweight='bold',
            color=INK)
    ax.text(sx + sw / 2, sy1 - 0.33, 'against the true response', ha='center', va='center', fontsize=7,
            color=INK)
    for y, head, text in ((2.02, 'Each list', 'net gain, and the share\nof helped students it\nreaches, against random\n'
                                              'and the perfect list'),
                          (1.00, 'Each explanation', 'is its top feature a\ntrue moderator?')):
        ax.text(sx + 0.12, y, head, ha='left', va='top', fontsize=7.5, fontweight='bold', color=INK)
        ax.text(sx + 0.12, y - 0.15, text, ha='left', va='top', fontsize=7, color=INK, linespacing=1.15)
    arrow((c[3] + w, yt + h / 2), (sx, yt + h / 2))
    arrow((c[3] + w, yb + h / 2), (sx, yb + h / 2))
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    m = pd.read_csv(os.path.join(EXP, 'm_worlds.csv'))
    k = m[m.budget == 'K=20%']
    with open(os.path.join(EXP, 'm_risk_pipeline.json')) as fh:
        pipe = json.load(fh)
    save(concept(), 'fig1_concept.pdf')
    save(design(), 'fig_design.pdf')
    save(reach(k, pipe), 'fig_reach.pdf')
    save(lever(pd.read_csv(os.path.join(EXP, 'm_lever_top1.csv')), pipe), 'fig3_lever.pdf')
    save(trial_size(pd.read_csv(os.path.join(EXP, 't_trial_size_summary.csv')), pipe), 'fig4_trial_size.pdf')
    with open(os.path.join(EXP, 'a1_pooled_re.json')) as fh:
        save(audit(json.load(fh)), 'fig_audit.pdf')


if __name__ == '__main__':
    main()
