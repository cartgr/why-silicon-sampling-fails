"""Level 1, figures. Rebuild the figures and the generated tables of the paper from the summary results in results/."""
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .. import paths

OUT = paths.OUTPUT / 'figures'
O = paths.RESULTS

def oklch(L, C, h):
    """sRGB hex of an OKLCH colour (lightness 0 to 1, chroma, hue in degrees)."""
    a, b = C * np.cos(np.radians(h)), C * np.sin(np.radians(h))
    l, m, t = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, (L - 0.1055613458 * a - 0.0638541728 * b) ** 3, (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    rgb = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * t, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * t,
           -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * t]
    enc = [12.92 * v if v <= 0.0031308 else 1.055 * max(v, 0) ** (1 / 2.4) - 0.055 for v in rgb]
    return matplotlib.colors.to_hex([min(max(v, 0), 1) for v in enc])


# One colour per role, the same in every figure.
#   INK      real respondents and everything computed from real data (theorem lines, the best-guess population)
#   PERSONA  what a model's personas answer: the deep shade, because personas are the subject of every figure
#   DIRECT   what a model states when asked directly: a lighter shade of the same hue
# Models are told apart by marker shape, position and labels, never by hue. The hue sits next to the template's link blue.
INK, INK2, GRID = '#1A1A1A', '#333333', '#E2E4E9'
PERSONA = oklch(0.42, 0.13, 262)
MID = oklch(0.56, 0.11, 259)
DIRECT = oklch(0.70, 0.085, 256)
GREY = '#8B8F98'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.3, 'ytick.labelsize': 6.3,
    'axes.labelpad': 2.5, 'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0, 'axes.titlepad': 4.0,
    'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
    'ytick.major.size': 2.5, 'xtick.direction': 'in', 'ytick.direction': 'in',
    'lines.markeredgecolor': 'white', 'lines.markeredgewidth': 0.5, 'patch.linewidth': 0.5, 'grid.color': GRID, 'grid.linewidth': 0.4,
    'legend.labelspacing': 0.3, 'legend.handletextpad': 0.4, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'legend.fontsize': 6.3, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'pgf.texsystem': 'pdflatex',
    'pgf.rcfonts': False,
    'pgf.preamble': (r'\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage{mathptmx}'
                     r'\DeclareUnicodeCharacter{221E}{\ensuremath{\infty}}')})
M6 = ['luna', 'sol', 'astra', 'haiku', 'sonnet', 'opus']
NAME = {'luna': 'Luna', 'sol': 'Sol', 'astra': 'Astra', 'haiku': 'Haiku', 'sonnet': 'Sonnet', 'opus': 'Opus'}
NAME_ALL = NAME


def save(fig, name):
    # Multi-line labels: the serif font has tall line metrics, so the default spacing leaves a visible gap.
    for t in fig.findobj(matplotlib.text.Text):
        if '\n' in t.get_text():
            t.set_linespacing(0.92)
    # Bar charts: inward tick marks would cut into the bars, so the category axis carries labels only.
    for ax in fig.axes:
        if ax.patches:
            ax.tick_params(axis='x', length=0)
    fig.savefig(OUT / f'{name}.pdf', backend='pgf')
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)
    print('wrote', name)


def plain(text):
    """Table cells in the text font: digits leave math mode, only signs and superscripts stay in it."""
    text = re.sub(r'\$([<>])([0-9.,]+)\$', r'$\1$\2', text)
    text = re.sub(r'\$([0-9.,]+)\^\\ast\$', r'\1$^\\ast$', text)
    text = re.sub(r'\$-([0-9.,]+)\$', r'$-$\1', text)
    return re.sub(r'\$([0-9.,]+)\$', r'\1', text)


def grid_y(ax):
    ax.grid(axis='y', color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ Figure 2: error across model sizes
def fig_equiv():
    """Errors of the direct estimate and of 200 personas on all items, with a statistic that cannot be computed counted as zero."""
    panels = [
        ('regression', 'Regression effects', 'Error in percentage points', [0, 10, 20, 30, 40]),
        ('relationships', 'Relationship strength', 'Absolute error in Cramér’s $V$', [0, .05, .10, .15, .20]),
        ('shares', 'Answer shares', 'Total variation distance', [0, .15, .30, .45, .60]),
    ]
    with (O / 'main_comparison' / 'analysis1.csv').open() as f:
        one = {(r['statistic'], r['population'], r['model']): r for r in csv.DictReader(f)
               if r['variant'] == 'zero' and r['survey'] == 'ALL'}
    routes = [('D', '#5886AC', 'o', 'Direct estimate'),
              ('P', '#203F73', 's', '200 personas')]
    benchmark_color = '#535C64'
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.98))
    fig.subplots_adjust(left=.04, right=.995, bottom=.30, top=.78, wspace=.24)
    for ax, (task, title, unit, ticks) in zip(axes, panels):
        ax.axhline(float(one[task, 'R', '']['error']), color=benchmark_color, linewidth=.8, linestyle=(0, (3, 2)), zorder=1)
        if (task, 'ZERO', '') in one:
            ax.axhline(float(one[task, 'ZERO', '']['error']), color=benchmark_color, linewidth=.8, linestyle=(0, (1, 1.6)), zorder=1)
        for family_start, models in [(0, M6[:3]), (3.55, M6[3:])]:
            x = family_start + np.arange(len(models))
            for pop, color, marker, _ in routes:
                values, low, high = np.array([[float(one[task, pop, m][k]) for m in models] for k in ('error', 'lo', 'hi')])
                ax.vlines(x, low, high, color=color, lw=.6, alpha=.7, zorder=2)
                ax.plot(x, values, color=color, linewidth=1.15, marker=marker, markersize=4, markeredgewidth=.4, zorder=3)
        ax.set_title(title, loc='left', fontweight='bold', fontsize=8.4)
        ax.set_xticks([0, 1, 2, 3.55, 4.55, 5.55], labels=[NAME[m] for m in M6],
                      rotation=42, ha='right', rotation_mode='anchor')
        ax.set_xlim(-.32, 5.90)
        ax.set_yticks(ticks, labels=[f'{t:.2f}'.lstrip('0') if 0 < t < 1 else str(t) for t in ticks])
        ax.set_ylim(0, ticks[-1] * 1.08)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        ax.tick_params(length=0, labelsize=6.7, pad=2.5)
        ax.set_xlabel(unit, labelpad=3, fontsize=7)
        grid_y(ax)
    handles = [plt.Line2D([], [], linestyle='none', color=color, marker=marker, markersize=4.8,
                          label=label) for _, color, marker, label in routes]
    handles.append(plt.Line2D([], [], color=benchmark_color, linewidth=.8, linestyle=(0, (3, 2)),
                              label='Real sample of 200'))
    handles.append(plt.Line2D([], [], color=benchmark_color, linewidth=.8, linestyle=(0, (1, 1.6)),
                              label='No-relationship baseline'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1.02), ncol=4,
               fontsize=7.4, handlelength=1.3, columnspacing=1.6)
    save(fig, 'fig_equiv')

    # Appendix table: errors on the items that both estimates can compute, with equivalent sample sizes.
    tasks = [('shares',), ('relationships',), ('regression',), ('groups',)]
    with (O / 'equivalent_sample_sizes' / 'results.csv').open() as f:
        rows = {(r['task'], r['model'], r['route']): r for r in csv.DictReader(f)}
    routes = [('direct', None, None, 'Direct estimate'), ('personas', None, None, '200 personas')]

    def size(n, minimum):
        # 650 is the largest real sample tested and `minimum` the smallest usable one, so both are bounds.
        if n <= minimum:
            return f'<{minimum:.0f}'
        if n >= 650:
            return '>650'
        return f'{n:.1f}' if n < 10 else f'{n:.0f}'

    table = []
    for k, (route, _, _, label) in enumerate(routes):
        if k:
            table.append(r'\midrule')
        # No \multicolumn here: it cannot be the first token of an \input inside a tabular.
        table.append(r'\emph{' + label + r'}' + ' &' * 8 + r' \\')
        for model in M6:
            cells = [NAME[model]]
            for task, *_ in tasks:
                row = rows[task, model, route]
                error = float(row['error']) * (100 if task == 'groups' else 1)
                cells.append(f'{error:.3f}'.lstrip('0') if task in ('shares', 'relationships') else f'{error:.1f}')
                minimum = float(row['minimum'])
                n, lo, hi = (size(float(row[c]), minimum) for c in ('equivalent', 'lo', 'hi'))
                cells.append('$' + n + '$' if lo == hi == n else f'${n}$ [${lo}$, ${hi}$]')
            table.append(' & '.join(cells) + r' \\')
    (OUT / 'fig_equiv_errors.tex').write_text(plain('\n'.join(table)) + '\n')


# ------------------------------------------------------------------ Figure 4: each estimated effect against the real effect
def fig_effects():
    """Every regression effect of the ten surveys, estimated against real. Effects beyond 100 points sit on the edge."""
    with (O / 'covariance_parts' / 'effects.csv').open() as f:
        rows = list(csv.DictReader(f))
    with (O / 'main_comparison' / 'analysis1.csv').open() as f:
        one = {(r['population'], r['model']): float(r['error']) for r in csv.DictReader(f)
               if r['variant'] == 'zero' and r['survey'] == 'ALL' and r['statistic'] == 'regression'}
    A = json.loads((O / 'covariance_parts' / 'effects_corr.json').read_text())
    panels = [('R', 'Real sample of 200', INK, one['R', ''], A['R']),
              ('D', 'Direct estimate', '#5886AC', one['D', 'MEAN'], A['D']),
              ('P', '200 personas', '#203F73', one['P', 'MEAN'], A['P']),
              ('C', 'Corrected personas', MID, one['C', 'MEAN'], A['C'])]
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.86), sharey=True)
    fig.subplots_adjust(left=.065, right=.995, bottom=.215, top=.87, wspace=.09)
    lim = 100
    for ax, (pop, title, color, err, a2) in zip(axes, panels):
        t = np.array([float(r['real']) for r in rows if r['population'] == pop])
        e = np.array([float(r['estimate']) for r in rows if r['population'] == pop])
        ax.axhline(0, color='#535C64', linewidth=.8, linestyle=(0, (1, 1.6)), zorder=1)
        ax.plot([-lim, lim], [-lim, lim], color='#535C64', linewidth=.8, linestyle=(0, (3, 2)), zorder=1)
        ax.scatter(t, np.clip(e, -lim, lim), s=3.2 if pop != 'R' else 5, color=color, alpha=.34 if pop != 'R' else .6,
                   linewidths=0, zorder=3, clip_on=False)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xticks([-100, -50, 0, 50, 100]); ax.set_yticks([-100, -50, 0, 50, 100])
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(title, loc='left', fontweight='bold', fontsize=7.6)
        note = f'mean error {err:.1f}\ncorrelation ' + f'{a2["pearson"]:.2f}'.lstrip('0')
        ax.text(.035, .965, note, transform=ax.transAxes, ha='left', va='top', fontsize=6.3, linespacing=1.15,
                bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1.0), zorder=5)
        ax.tick_params(length=0, labelsize=6.5, pad=2.5)
        ax.spines['left'].set_visible(False); ax.spines['bottom'].set_color(GRID)
        ax.grid(color=GRID, linewidth=0.4); ax.set_axisbelow(True)
        ax.set_xlabel('Real effect', labelpad=2.5, fontsize=7)
    axes[0].set_ylabel('Estimated effect', fontsize=7)
    save(fig, 'fig_effects')


# ------------------------------------------------------------------ Figure 1: the worked example
EXAMPLE_MODEL = 'astra'   # the question was chosen by a rule on the real data alone, the model shown was chosen afterwards


def fig_example():
    d = json.load((O / 'worked_example' / 'example.json').open())
    q = d['questions'][d['choice']['chosen']]
    m = EXAMPLE_MODEL
    real, per, ask = q['REAL'], q['models'][m]['PERSONAS'], q['models'][m]['ASKED']
    shown = lambda b: b['rate_yes'] if (isinstance(b['n_valid'], int) and b['n_valid'] >= 10) else None
    cols = [('Real respondents', real['shares'], [shown(b) for b in real['by_answer']], INK, real['rate_yes_all_valid_outcome']),
            (f'{NAME_ALL[m]} asked directly', ask['shares'], ask['rate_yes'], DIRECT, ask['rate_yes_implied_overall']),
            (f'{NAME_ALL[m]} personas', per['shares'], [shown(b) for b in per['by_answer']], PERSONA, per['rate_yes_all_valid_outcome'])]
    fig, axes = plt.subplots(2, 3, figsize=(3.3, 1.6), sharex=True, sharey='row', gridspec_kw={'height_ratios': [1, 1]})
    x = np.arange(1, 6)
    for j, (title, shares, rates, col, overall) in enumerate(cols):
        a, b = axes[0, j], axes[1, j]
        a.bar(x, shares, width=0.72, color=col, zorder=3)
        a.set_title(title, fontsize=6.3, fontweight='bold', loc='center', pad=3)
        a.set_ylim(0, 0.9)
        a.set_yticks([0, 0.4, 0.8])
        grid_y(a)
        xs = [xi for xi, r in zip(x, rates) if r is not None]
        ys = [r for r in rates if r is not None]
        b.plot(xs, ys, color=col, linewidth=1.25, marker='o', markersize=3.0, markeredgecolor='white', markeredgewidth=0.4, zorder=3,
               clip_on=False)
        b.text(0.62, 0.10, f'{round(100 * overall):d}% evacuated', fontsize=5.8, ha='left', va='bottom')
        b.set_ylim(0, 1.04)
        b.set_yticks([0, 0.5, 1.0])
        b.set_xticks(x)
        b.set_xlim(0.4, 5.6)
        grid_y(b)
    axes[0, 0].set_ylabel('Share giving\neach answer', fontsize=6.8)
    axes[1, 0].set_ylabel('Share who\nevacuated', fontsize=6.8)
    fig.tight_layout(w_pad=0.5, h_pad=0.6, rect=(0, 0.06, 1, 1))
    fig.text(0.5, 0.0, 'Believed flooding of home was extremely likely (1) to extremely unlikely (5)', fontsize=6.6, ha='center', va='bottom')
    save(fig, 'fig_example')


# ------------------------------------------------------------------ Tables of every population (rule: uncomputable counts as zero)
def fig_tables():
    with (O / 'main_comparison' / 'analysis1.csv').open() as f:
        one = {(r['statistic'], r['population'], r['model']): r for r in csv.DictReader(f)
               if r['variant'] == 'zero' and r['survey'] == 'ALL'}
    with (O / 'main_comparison' / 'analysis2.csv').open() as f:
        two = {(r['scale'], r['population'], r['part']): float(r['slope']) for r in csv.DictReader(f)
               if r['analysis'] == 'eight groups' and r['survey'] == 'ALL'}
    with (O / 'main_comparison' / 'analysis3.csv').open() as f:
        three = {(r['population'], r['model'], r['measure']): float(r['value']) for r in csv.DictReader(f) if r['survey'] == 'ALL'}
    A = json.loads((O / 'covariance_parts' / 'partA.json').read_text())
    B = json.loads((O / 'covariance_parts' / 'results.json').read_text())
    # Standardised column: each covariance divided by the standard deviations of its own population (covariance_standardised).
    own = {k: v['within'][0] for k, v in json.loads((O / 'covariance_standardised' / 'results.json').read_text())['slopes']['own_zero'].items()}
    STATS = [('regression', 1), ('relationships', 3), ('shares', 3)]

    def num(v, d):
        return f'{v:.{d}f}' if d == 1 else f'{v:.{d}f}'.lstrip('0')

    def cell(stat, d, keys, interval=False):
        if any(k not in one for k in ((stat,) + key for key in keys)):
            return '--'
        rows = [one[(stat,) + key] for key in keys]
        v = float(np.mean([float(r['error']) for r in rows]))
        if interval and len(rows) == 1 and rows[0]['lo']:
            return f"${num(v, d)}$ [${num(float(rows[0]['lo']), d)}$, ${num(float(rows[0]['hi']), d)}$]"
        return f'${num(v, d)}$'

    def line(label, keys, interval=False):
        return label + ' & ' + ' & '.join(cell(st, d, keys, interval) for st, d in STATS) + r' \\'

    LH = [('luna',), ('haiku',)]
    main = [
        r'\emph{Reference points} & & & \\',
        line('Real sample of 200', [('R', '')]),
        line('No-relationship baseline', [('ZERO', '')]),
        r'\midrule', r'\emph{The six models} & & & \\',
        line('Direct estimate', [('D', 'MEAN')]),
        line('200 personas', [('P', 'MEAN')]),
        line(r'200 personas, answer shares corrected within groups$^\dagger$', [('C', 'MEAN')]),
        r'\midrule', r'\emph{Luna and Haiku} & & & \\',
        line('200 personas', [('P', 'luna'), ('P', 'haiku')]),
        line('2,000 personas', [('P2000', 'luna'), ('P2000', 'haiku')]),
        line('200 personas of other respondents', [('Z0', 'luna'), ('Z0', 'haiku')]),
        line(r'\quad with ten real answers added to each profile', [('ZA', 'luna'), ('ZA', 'haiku')]),
        r'\midrule', r'\emph{Real data without a language model} & & & \\',
        line(r'Real sample of 200, answers shuffled within groups$^\dagger$', [('S', '')]),
        line('Best-guess population built from real data', [('FX', '')]),
    ]
    (OUT / 'tab_populations.tex').write_text(plain('\n'.join(main)) + '\n')

    # Robustness: the regression rows with five random questions per outcome, beside the main analysis.
    rnd = json.loads((O / 'random_predictors' / 'results.json').read_text())['errors']

    def pair(label, keys, rkey):
        return f"{label} & {cell('regression', 1, keys)} & ${rnd[rkey][0]:.1f}$ \\\\"
    random_rows = [
        pair('Real sample of 200', [('R', '')], 'real200'), pair('No-relationship baseline', [('ZERO', '')], 'zero'), r'\midrule',
        pair('Direct estimate, mean of six models', [('D', 'MEAN')], 'direct_MEAN6'),
        pair('200 personas, mean of six models', [('P', 'MEAN')], 'personas_MEAN6'),
        pair('200 personas, answer shares corrected within groups', [('C', 'MEAN')], 'corrected_MEAN6'), r'\midrule',
        pair('200 personas, Luna and Haiku', LH and [('P', 'luna'), ('P', 'haiku')], 'personas_MEAN2'),
        pair('2,000 personas, Luna and Haiku', [('P2000', 'luna'), ('P2000', 'haiku')], 'p2000_MEAN2'),
        pair('200 personas of other respondents, Luna and Haiku', [('Z0', 'luna'), ('Z0', 'haiku')], 'other_respondents_MEAN2'),
        pair(r'\quad with ten real answers added to each profile', [('ZA', 'luna'), ('ZA', 'haiku')], 'tenanswers_MEAN2'), r'\midrule',
        pair('Real sample of 200, answers shuffled within groups', [('S', '')], 'shuffled'),
        pair('Best-guess population built from real data', [('FX', '')], 'bestguess'),
    ]
    (OUT / 'tab_random.tex').write_text(plain('\n'.join(random_rows)) + '\n')

    full = [line('Real sample of 200', [('R', '')], True), line('No-relationship baseline', [('ZERO', '')], True), r'\midrule']
    for pop, label in (('D', 'Direct estimate'), ('P', '200 personas'), ('C', 'Corrected answer shares')):
        for m in M6:
            full.append(line(f'{label}, {NAME[m]}', [(pop, m)], True))
        full.append(line(f'{label}, mean of six', [(pop, 'MEAN')], True))
        full.append(r'\midrule')
    for pop, label in (('P2000', '2,000 personas'), ('Z0', '200 personas of other respondents'), ('ZA', 'The same with ten real answers')):
        for m in ('luna', 'haiku'):
            full.append(line(f'{label}, {NAME[m]}', [(pop, m)], True))
    full += [r'\midrule', line('Real sample of 200, answers shuffled within groups', [('S', '')], True),
             line('Best-guess population built from real data', [('FX', '')], True)]
    (OUT / 'tab_populations_full.tex').write_text(plain('\n'.join(full)) + '\n')

    def d2(v):
        return f'{v:.2f}'.lstrip('0') if v < 1 else f'{v:.2f}'

    a2 = A['A2']
    within6 = float(np.mean([two['raw', f'P|{m}', 'within'] for m in M6]))
    between6 = 1 - float(np.mean([B['B3'][f'personas_{m}_crossfit']['within_share_slope'][0] for m in M6]))
    real_between = 1 - B['B3']['real200_crossfit']['within_share_slope'][0]
    changes = [
        f"Real sample of 200 & ${d2(two['raw', 'R', 'within'])}$ & ${d2(real_between)}$ & ${d2(a2['real200']['share_exactly_zero'][0])}$ & ${d2(a2['real200']['nonzero_ratio'][0])}$ \\\\",
        f"Best guesses from real data & ${d2(two['raw', 'FX', 'within'])}$ & $1.00^\\ast$ & ${d2(a2['bestguess']['share_exactly_zero'][0])}$ & ${d2(a2['bestguess']['nonzero_ratio'][0])}$ \\\\",
        f"200 personas & ${d2(within6)}$ & ${d2(between6)}$ & ${d2(a2['personas_pooled6']['share_exactly_zero'][0])}$ & ${d2(a2['personas_pooled6']['nonzero_ratio'][0])}$ \\\\",
    ]
    (OUT / 'tab_changes.tex').write_text(plain('\n'.join(changes)) + '\n')

    parts = [f"Real sample of 200 & ${d2(two['raw', 'R', 'within'])}$ & ${d2(own['R'])}$ & ${d2(two['raw', 'R', 'between'])}$ & "
             f"${d2(real_between)}$ & ${d2(a2['real200']['share_exactly_zero'][0])}$ & ${d2(a2['real200']['nonzero_ratio'][0])}$ & "
             f"${d2(three['R', '', 'degenerate_rank_or_constant_event'])}$ \\\\",
             f"Best guesses from real data & ${d2(two['raw', 'FX', 'within'])}$ & ${d2(own['FX'])}$ & ${d2(two['raw', 'FX', 'between'])}$ & "
             f"$1.00$ & ${d2(a2['bestguess']['share_exactly_zero'][0])}$ & ${d2(a2['bestguess']['nonzero_ratio'][0])}$ & "
             f"${d2(three['FX', '', 'degenerate_rank_or_constant_event'])}$ \\\\", r'\midrule']
    for m in M6:
        parts.append(f"{NAME[m]} personas & ${d2(two['raw', f'P|{m}', 'within'])}$ & ${d2(own[f'P|{m}'])}$ & "
                     f"${d2(two['raw', f'P|{m}', 'between'])}$ & ${d2(1 - B['B3'][f'personas_{m}_crossfit']['within_share_slope'][0])}$ & "
                     f"${d2(a2[f'personas_{m}']['share_exactly_zero'][0])}$ & ${d2(a2[f'personas_{m}']['nonzero_ratio'][0])}$ & "
                     f"${d2(three['P', m, 'degenerate_rank_or_constant_event'])}$ \\\\")
    parts.append(r'\midrule')
    for m in M6:
        parts.append(f"{NAME[m]} personas, corrected & ${d2(two['raw', f'C|{m}', 'within'])}$ & ${d2(own[f'C|{m}'])}$ & "
                     f"${d2(two['raw', f'C|{m}', 'between'])}$ & & ${d2(a2[f'corrected_{m}']['share_exactly_zero'][0])}$ & "
                     f"${d2(a2[f'corrected_{m}']['nonzero_ratio'][0])}$ & \\\\")
    (OUT / 'tab_parts.tex').write_text(plain('\n'.join(parts)) + '\n')
    print('wrote tables')
    for name in ('tab_populations', 'tab_changes'):
        print((OUT / f'{name}.tex').read_text())


def main(which=None):
    """Build the named outputs (default: all four). Writes to output/figures."""
    OUT.mkdir(parents=True, exist_ok=True)
    for w in which or ('example', 'equiv', 'effects', 'tables'):
        globals()[f'fig_{w}']()
