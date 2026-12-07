"""Fig. 2: test accuracy versus cumulative two-way application traffic, from raw run histories.
Panels: every benchmark dataset on which FedQuarter was run, plus the scale check when fewer than four.
Usage: python -I make_fig_v4.py runs.json OUT_PREFIX"""
import json
import sys
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
                     'font.size': 7.5, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5})
rows = json.load(open(sys.argv[1]))
if not any(r['method'] == 'quarter' for r in rows):   # before the quarter-rounds runs: the earlier figure
    QUARTER_MISSING = True
MiB, GiB = 2 ** 20, 2 ** 30
main = [r for r in rows if r['stage'] in ('main', 'gray/main')]
scale = [r for r in rows if r['stage'] == 'scale_main']
# key, label, color, linestyle, width, marker
SERIES = [
    ('fp16_64', 'FedQuarter (ours)', '#2a78d6', '-', 2.0, None),
    ('fp16', 'FP16 only', '#eb6834', (0, (4, 1.5)), 1.2, None),
    ('less_frequent', 'Half rounds only', '#1baf7a', (0, (2, 1.2)), 1.2, None),
    ('int8up_64', 'FedQuarter-8 (ours)', '#6250d6', '-', 1.3, 'o'),
    ('int8_2way', '8-bit two-way (stateful)', '#e87ba4', (0, (1, 1)), 1.5, None),
    ('matched_fp16', 'Matched-EF + FP16 down', '#eda100', (0, (5, 1.5, 1, 1.5)), 1.2, None),
    ('quarter', 'Quarter rounds only', '#008300', (0, (2.5, 1.5)), 1.1, None),   # the 25%-budget control (FedDST-80 is in Table I)
    ('fedavg', 'FedAvg', '#5f5e5a', '-', 0.9, None),
]
if 'QUARTER_MISSING' in globals():
    SERIES = [('feddst80', 'FedDST (80%)', '#008300', (0, (2.5, 1.5)), 1.1, None) if k == 'quarter' else (k, *rest) for k, *rest in SERIES]
NAMES = {'mnist': 'MNIST', 'fmnist': 'Fashion-MNIST', 'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100'}
YLIM = {'mnist': (88, 97), 'fmnist': (72, 86), 'cifar10': (25, 61), 'cifar100': (5, 30)}
DSP = [ds for ds in ['mnist', 'fmnist', 'cifar10', 'cifar100'] if any(r['dataset'] == ds and r['method'] == 'fp16_64' for r in main)]
# Four panels at most: with all four datasets, MNIST (curves compressed near 95%) gives its panel to the scale check.
SHOWN = DSP if len(DSP) < 4 else [ds for ds in DSP if ds != 'mnist']
panels = [(ds, main, MiB, 'MiB') for ds in SHOWN]
if any(r['method'] == 'fp16_64' for r in scale):
    panels.append(('scale', scale, GiB, 'GiB'))
assert len(panels) <= 4


def mean_curve(rr, unit):
    by_round = defaultdict(list)
    for r in rr:
        for rnd, b, a in r['curve']:
            by_round[rnd].append((b, a))
    pts = []
    for rnd in sorted(by_round):
        v = by_round[rnd]
        if len(v) == len(rr):
            pts.append((sum(b for b, _ in v) / len(v) / unit, sum(a for _, a in v) / len(v)))
    return pts


fig, axes = plt.subplots(1, len(panels), figsize=(7.16, 1.64))
letters = 'abcde'
for i, (ax, (ds, pool, unit, uname)) in enumerate(zip(axes, panels)):
    if ds == 'scale':
        sel = lambda r, key: r['method'] == key  # noqa: E731
        assert len({r['dense_horizon'] for r in pool}) == 1  # FedAvg's full-schedule traffic, same for every scale run
        ref = pool[0]['dense_horizon'] / unit
        top = max(a for r in pool for _, _, a in r['curve'])
        ylim = (0, 2 * int(top / 2 + 1.5))
        title = f'({letters[i]}) Scale check, CIFAR-100'
    else:
        sel = lambda r, key, ds=ds: r['dataset'] == ds and r['method'] == key  # noqa: E731
        ref = next(r['dense_horizon'] for r in pool if r['dataset'] == ds and r['method'] == 'fedavg') / unit
        ylim = YLIM[ds]
        title = f'({letters[i]}) {NAMES[ds]}'
    for f, lab in [(0.25, '25%'), (0.5, '50%')]:
        ax.axvline(f * ref, color='#8a8984', lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.text(f * ref + 0.012 * ref, ylim[0] + 0.03 * (ylim[1] - ylim[0]), lab, fontsize=6, ha='left', va='bottom', color='#52514e',
                bbox=dict(facecolor='white', edgecolor='none', pad=0.3), zorder=4)
    for key, label, color, ls, lw, marker in reversed(SERIES):
        rr = [r for r in pool if sel(r, key)]
        if not rr:
            continue
        pts = mean_curve(rr, unit)
        x, y = [p[0] for p in pts], [p[1] for p in pts]
        ax.plot(x, y, color=color, ls=ls, lw=lw, marker=marker, markevery=max(1, len(x) // 6) if marker else None,
                markersize=2.6, markerfacecolor=color, markeredgecolor='white', markeredgewidth=0.4,
                solid_capstyle='round', zorder=3)
    ax.set_xlim(0, ref * 1.0)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=7.5, pad=3)
    ax.set_xlabel(f'Two-way traffic ({uname})', fontsize=7)
    ax.grid(True, color='#e4e3de', lw=0.5, zorder=0)
    ax.tick_params(labelsize=6.5)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('Test accuracy (%)', fontsize=7)
handles = [Line2D([0], [0], color=c, ls=ls, lw=lw, marker=m, markersize=2.6, markerfacecolor=c, markeredgecolor='white')
           for _, _, c, ls, lw, m in SERIES]
fig.legend(handles, [s[1] for s in SERIES], loc='upper center', ncol=4, fontsize=6.6, frameon=False,
           bbox_to_anchor=(0.5, 1.01), handlelength=2.6, columnspacing=1.6, handletextpad=0.5)
fig.subplots_adjust(left=0.055, right=0.995, bottom=0.19, top=0.74, wspace=0.28 if len(panels) > 3 else 0.22)
fig.savefig(sys.argv[2] + '.pdf')
fig.savefig(sys.argv[2] + '.png', dpi=300)
print('ok', [p[0] for p in panels])
