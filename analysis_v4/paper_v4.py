"""Fill the FedQuarter paper from the run records. Every data-dependent sentence, table, and caption is
generated here from results.json / runs.json and the replay ledgers, and assertions stop the build when
the data no longer support a sentence's wording. Writes paper_v4/main.tex and facts_v4.json, then compiles.

Usage: python -I paper_v4.py results.json runs.json
"""
import json
import math
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

R = json.load(open(sys.argv[1]))
RUNS = json.load(open(sys.argv[2]))
EXT = '--extended' in sys.argv[3:]      # 8-page version: cited baselines in Table I and an appendix (paper_v4/extended/)
ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / 'major_revision'
D = Path(__import__('os').environ.get('PAPER_DIR', Path(__file__).resolve().parents[1] / 'paper_v4'))
S, C, SC, SCC = R['summary'], R['contrasts'], R['scale'], R['scale_contrasts']
ALL = ['mnist', 'fmnist', 'cifar10', 'cifar100']
DSP = [ds for ds in ALL if f'{ds}|fp16_64' in S]          # datasets on which FedQuarter was run
if __import__('os').environ.get('PREVIEW_DATASETS'):      # layout preview on a subset; never used for the delivered paper
    DSP = [d for d in DSP if d in __import__('os').environ['PREVIEW_DATASETS'].split(',')]
NAME = {'mnist': 'MNIST', 'fmnist': 'Fashion-MNIST', 'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100'}
SHORT = {'mnist': 'MNIST', 'fmnist': 'F-MNIST', 'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100'}
CITE = {'mnist': 'lecun1998mnist', 'fmnist': 'xiao2017fashion', 'cifar10': 'krizhevsky2009cifar', 'cifar100': 'krizhevsky2009cifar'}
GRAY = {'mnist', 'fmnist'}
GRID = {'gray': [0.01, 0.03, 0.1], 'cifar': [0.03, 0.1, 0.3]}
CHANCE = {'mnist': 10.0, 'fmnist': 10.0, 'cifar10': 10.0, 'cifar100': 1.0}
LABEL = {'fp16_64': '\\fq{}', 'fp16': 'FP16 alone', 'less_frequent': 'half rounds alone',
         'matched_fp16': 'Matched-EF with an FP16 downlink', 'fixed_matched': 'Matched-EF', 'fixed10': 'Fixed-10-EF',
         'scheduled_topk_ef': 'Scheduled-EF', 'gap_sample': '\\ours{}', 'gap_weighted': '\\oursgw{}', 'fedavg': 'FedAvg',
         'fedprox': 'FedProx', 'scaffold': 'SCAFFOLD', 'prior': 'PRIOR', 'dgc': 'DGC', 'fixed_topk': 'plain \\topk{}',
         'feddst': 'FedDST-50', 'feddst80': 'FedDST-80'}
ABL = ['fp16', 'less_frequent', 'matched_fp16']
INT8 = ['int8up_64', 'int8_2way']        # 8-bit study (runner v9): FedQuarter-8 and the stateful 8-bit scheme
LABEL.update({'int8up_64': '\\fq{}-8', 'int8_2way': 'the stateful 8-bit scheme'})
LABEL.update({'quarter': 'quarter rounds alone', 'fedpaq': 'FedPAQ'})   # controls for the 25% budget (stacking_q.py)
FACTS = {'datasets': DSP}
PCT = '\\%'
WORD = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten', 11: 'eleven', 12: 'twelve'}


def andlist(xs):
    xs = list(xs)
    if not xs:
        return ''
    if len(xs) == 1:
        return xs[0]
    if len(xs) == 2:
        return f'{xs[0]} and {xs[1]}'
    return ', '.join(xs[:-1]) + ', and ' + xs[-1]


def nums(vals, nd=2, unit=''):
    """'84.25 and 27.22\\%' style list in dataset order."""
    return andlist([f'{v:.{nd}f}' for v in vals]) + unit


def signed(x, nd=2):
    return f"${'+' if x >= 0 else '-'}{abs(x):.{nd}f}$"


def rng(vals, nd=2):
    a, b = f'{min(vals):.{nd}f}', f'{max(vals):.{nd}f}'
    return a if a == b else f'{a}--{b}'


def mathlist(cs, nd=2):
    return andlist(f"${c['mean']:.{nd}f}$" for c in cs)


def ci(c, nd=2):
    return f'$[{c["ci"][0]:.{nd}f},{c["ci"][1]:.{nd}f}]$'


def orlist(xs):
    xs = list(xs)
    return andlist(xs) if len(xs) < 2 else (f'{xs[0]} or {xs[1]}' if len(xs) == 2 else ', '.join(xs[:-1]) + ', or ' + xs[-1])


def shown(x):
    return float(f'{x:.2f}')


def tdiff(ds, a, b, f):
    """Difference of the means as displayed in the tables (so the text matches the tables digit for digit)."""
    ea, eb = g(ds, a), g(ds, b)
    if f == 'final':
        return shown(ea['final']['mean']) - shown(eb['final']['mean'])
    return shown(ea['budget'][f]['mean']) - shown(eb['budget'][f]['mean'])


def g(ds, m):
    return S[f'{ds}|{m}']


def bud(ds, m, f):
    return g(ds, m)['budget'][f]['mean']


def pc(ds, a, b, f):
    """Paired contrast a - b over shared seeds (taken from b - a with the sign flipped when only that is stored)."""
    if f'{ds}|{a}-{b}|{f}' in C:
        c = C[f'{ds}|{a}-{b}|{f}']
    else:
        r = C[f'{ds}|{b}-{a}|{f}']
        assert 'mean' in r, (ds, b, a, f, r)
        c = dict(r, mean=-r['mean'], diffs=[-x for x in r['diffs']], ci=[-r['ci'][1], -r['ci'][0]])
    assert 'mean' in c, (ds, a, b, f, c)
    return c


DSN = andlist(NAME[d] for d in DSP)
EACH = 'both datasets' if len(DSP) == 2 else 'every dataset'
ALLM = sorted({k.split('|')[1] for k in S if k.split('|')[0] in DSP})
OLD = [m for m in ALLM if m not in INT8 and all(f'{ds}|{m}' in S for ds in DSP)]   # comparison before the 8-bit study
DS8 = [ds for ds in DSP if all(f'{ds}|{m}' in S for m in INT8)]                     # datasets the 8-bit study covers
HAVE8 = bool(DS8)
CONFIGS = sorted(OLD + (INT8 if HAVE8 else []))
ABL = [m for m in ABL + ['quarter'] if m in OLD]                                       # quarter rounds alone is a fourth ablation
HAVEQ, HAVEP = 'quarter' in OLD, 'fedpaq' in OLD
COMPACT = HAVEQ and HAVEP       # page limits: with the two controls added, a few secondary sentences give way (all numbers stay in facts and the bundle)
NCONF = len(CONFIGS)
DSN8 = andlist(NAME[d] for d in DS8)
EACH8 = EACH if DS8 == DSP else ('both datasets' if len(DS8) == 2 else f'all {WORD[len(DS8)]} datasets' if DS8 else '')
SCOPE8 = '' if DS8 == DSP else f', run on {DSN8},'
FACTS['datasets_8bit'] = DS8
FACTS['configurations'] = CONFIGS
main_runs = [r for r in RUNS if r['stage'] in ('main', 'gray/main') and r['dataset'] in DSP]
ref = {ds: next(r['dense_horizon'] for r in main_runs if r['dataset'] == ds and r['method'] == 'fedavg') for ds in DSP}


def rounds_of(ds):          # FedAvg's number of rounds T on a dataset
    return next(r['rounds'] for r in main_runs if r['dataset'] == ds and r['method'] == 'fedavg')

# ------------------------------------------------------------------ budgets: ranking at 25%
def ranking(ds, f, pool=None):
    c = [(bud(ds, m, f), m) for m in (pool or CONFIGS) if f'{ds}|{m}' in S and not g(ds, m)['failed_seeds'] and bud(ds, m, f) is not None]
    return [m for _, m in sorted(c, reverse=True)]


rank25 = {ds: ranking(ds, '0.25') for ds in DSP}
rank50 = {ds: ranking(ds, '0.5') for ds in DSP}
rank25o = {ds: ranking(ds, '0.25', OLD) for ds in DSP}
FACTS['rank25'] = rank25; FACTS['rank50'] = rank50; FACTS['rank25_without_8bit'] = rank25o
# At 25%, FedQuarter must lead every configuration without 8-bit packets, except that quarter rounds alone (whose schedule also ends
# within this budget) may lead it on some datasets; any other order needs new wording.
Q_TOP = [ds for ds in DSP if rank25o[ds][0] != 'fp16_64']
assert all(rank25o[ds][0] == 'quarter' and rank25o[ds][1] == 'fp16_64' for ds in Q_TOP), rank25o
FQ_TOP = [ds for ds in DSP if ds not in Q_TOP]
ABL_NEXT = not Q_TOP and all(set(rank25o[ds][1:1 + len(ABL)]) == set(ABL) for ds in DSP)      # do the ablations come right after FedQuarter?
assert ABL_NEXT or HAVEQ or HAVEP, rank25o                                       # (they did before the two controls were added)
second = [next(m for m in rank25o[ds] if m in ABL and not (Q_TOP and m == 'quarter')) for ds in DSP]   # the closest (other) ablation
FACTS.update(quarter_leads_25=Q_TOP)
best_base = [next(m for m in rank25o[ds] if m != 'fp16_64' and m not in ABL) for ds in DSP]
fq25 = [bud(ds, 'fp16_64', '0.25') for ds in DSP]
fa25 = [bud(ds, 'fedavg', '0.25') for ds in DSP]
lead2 = [tdiff(ds, 'fp16_64', m, '0.25') for ds, m in zip(DSP, second)]
leadb = [tdiff(ds, 'fp16_64', m, '0.25') for ds, m in zip(DSP, best_base)]
FACTS.update(fq25=fq25, fedavg25=fa25, second=second, lead_second=lead2, best_baseline=best_base, lead_baseline=leadb)


def per_ds_names(methods):
    if len(set(methods)) == 1:
        return LABEL[methods[0]]
    return andlist(f'{LABEL[m]} on {NAME[ds]}' for ds, m in zip(DSP, methods))


# FedDST-80
dst25 = {ds: bud(ds, 'feddst80', '0.25') for ds in DSP}
dst_ratio = [g(ds, 'feddst80')['ratio']['mean'] for ds in DSP]
assert all(0.19 < x < 0.21 for x in dst_ratio)
dst_chance = [ds for ds in DSP if dst25[ds] < CHANCE[ds] + 0.5]
dst_live = [ds for ds in DSP if ds not in dst_chance]
dst_text = 'FedDST-80, which uses about a fifth of FedAvg\'s traffic,'
parts = []
if dst_live:
    parts.append(f"is {nums([tdiff(ds, 'fp16_64', 'feddst80', '0.25') for ds in dst_live])} points behind on {andlist(NAME[d] for d in dst_live)}")
if dst_chance:
    parts.append(f"stays at chance level on {andlist(NAME[d] for d in dst_chance)}")
dst_text += ' ' + ' and '.join(parts)

# FedQuarter vs FP16 alone at 25% (paired, five seeds) and at 50%
v25 = [pc(ds, 'fp16_64', 'fp16', '0.25') for ds in DSP]
assert all(c['n'] == 5 and min(c['diffs']) > 0 and abs(c['signflip_p'] - 0.0625) < 1e-9 for c in v25)
v25h = [pc(ds, 'fp16_64', 'less_frequent', '0.25') for ds in DSP]
assert all(c['n'] == 5 and min(c['diffs']) > 0 for c in v25h)
v50 = [pc(ds, 'fp16_64', 'fp16', '0.5') for ds in DSP]
fav50 = [sum(x < 0 for x in c['diffs']) for c in v50]
d50b = [-tdiff(ds, 'fp16_64', 'fp16', '0.5') for ds in DSP]          # FP16 alone minus FedQuarter at 50%, as displayed
fp_wins = [ds for ds, x in zip(DSP, d50b) if x > 0]
excl50 = [NAME[ds] for ds, c in zip(DSP, v50) if not (c['ci'][0] <= 0 <= c['ci'][1])]
if len(fp_wins) == len(DSP):
    s50 = (f"With half of FedAvg's traffic, FP16 alone, which by then has finished all but its last round, beats the final model of \\fq{{}} by {nums(d50b)} points"
           + (f", in {WORD[fav50[0]]} of five pairs on {'each dataset' if len(DSP) > 1 else NAME[DSP[0]]}" if len(set(fav50)) == 1 else
              f" (in {andlist(WORD[x] for x in fav50)} of five pairs)")
           + (", although no interval excludes zero" if not excl50 else
              (" (every interval excludes zero)" if len(excl50) == len(DSP) else f", but the interval excludes zero only on {andlist(excl50)}")) + ". ")
else:
    fq_w = [ds for ds in DSP if ds not in fp_wins]
    s50 = (f"With half of FedAvg's traffic, FP16 alone, which then finishes all but its last round, surpasses \\fq{{}}'s final model on "
           f"{andlist(NAME[d] for d in fp_wins)} (by {nums([x for d, x in zip(DSP, d50b) if d in fp_wins])} points) but not on {andlist(NAME[d] for d in fq_w)}. ")
FACTS['fp16_minus_fq_50_displayed'] = d50b
FACTS.update(fq_minus_fp16_25=[c['mean'] for c in v25], fq_minus_fp16_50=[c['mean'] for c in v50], fp16_wins_50=fav50)


# which evaluation round each budget score comes from (main benchmark evaluates every round)
def budget_round(r, f):
    used = [rnd for rnd, b, _ in r['curve'] if b <= f * ref[r['dataset']]]
    return used[-1] if used else None


edge = {}
for m, f in [('fp16_64', 0.25), ('fp16', 0.5)]:
    rr = [r for r in main_runs if r['method'] == m]
    assert all(budget_round(r, f) == r['curve'][-1][0] - 1 for r in rr), m
    edge[m] = max(100 * (r['total'] / ref[r['dataset']] - f) for r in rr)
assert all(budget_round(r, 0.5) == r['curve'][-1][0] for r in main_runs if r['method'] == 'less_frequent')
edge_max = math.ceil(1000 * max(edge.values())) / 1000
edge8 = None
if HAVE8:
    rr = [r for r in main_runs if r['method'] == 'int8_2way']
    assert all(budget_round(r, 0.25) == r['curve'][-1][0] - 1 for r in rr)
    edge8 = max(100 * (r['total'] / ref[r['dataset']] - 0.25) for r in rr)
    assert all(budget_round(r, 0.25) == r['curve'][-1][0] for r in main_runs if r['method'] == 'int8up_64')
    FACTS['budget_edge_int8_2way_percent'] = edge8
FACTS['budget_edge_excess_percent'] = edge

s8 = ''
if HAVE8:
    top8 = [ds for ds in DS8 if rank25[ds][0] == 'int8_2way']
    fq8_25 = [pc(ds, 'int8up_64', 'fp16_64', '0.25') for ds in DS8]
    fq8_level = all(c['ci'][0] <= 0 <= c['ci'][1] for c in fq8_25)
    FACTS.update(int8_2way_top25=top8, fq8_minus_fq_25=[c['mean'] for c in fq8_25], fq8_level_25=fq8_level)
    assert top8, 'rewrite: the stateful 8-bit scheme is not first anywhere'
    assert fq8_level and all(tdiff(ds, 'int8_2way', 'fp16_64', '0.25') > 0 for ds in DS8), 'rewrite: "match or beat"'
    s8 = (f"At 25\\%, only the 8-bit configurations of Section~\\ref{{sec:int8}}{SCOPE8} match or beat \\fq{{}}: "
          "\\fq{}-8 matches it with three quarters of its traffic, and the stateful 8-bit scheme ranks first on "
          + (EACH8 if len(top8) == len(DS8) else andlist(NAME[d] for d in top8)) + ". ")

S_QTOP = ''
if Q_TOP:      # quarter rounds alone leads FedQuarter at 25% on some datasets
    qa = [tdiff(ds, 'fp16_64', 'quarter', '0.25') for ds in FQ_TOP]                  # FedQuarter ahead (displayed)
    qb = [tdiff(ds, 'quarter', 'fp16_64', '0.25') for ds in Q_TOP]                   # quarter rounds alone ahead (displayed)
    qc = [pc(ds, 'quarter', 'fp16_64', '0.25') for ds in Q_TOP]
    qz = all(c['ci'][0] <= 0 <= c['ci'][1] for c in qc)
    qw = [sum(x > 0 for x in c['diffs']) for c in qc]
    S_QTOP = (f"The remaining ablation, quarter rounds alone, whose schedule also ends within this budget, trails \\fq{{}} by {nums(qa)} points on "
              f"{andlist(NAME[d] for d in FQ_TOP)} but is {nums(qb)} points ahead on {andlist(NAME[d] for d in Q_TOP)} (ahead in "
              f"{andlist(WORD[w] for w in qw)} of five pairs; " + ("the interval contains zero" if qz and len(Q_TOP) == 1 else "every interval contains zero" if qz
                                                                    else "the interval excludes zero") + "). ")
    FACTS.update(quarter_lead_25=dict(zip(Q_TOP, qb)), fq_lead_quarter_25=dict(zip(FQ_TOP, qa)), quarter_lead_25_ci=[c['ci'] for c in qc])
res_main = (
    f"With a quarter of FedAvg's traffic, \\fq{{}} beats every baseline and {'every other ablation' if Q_TOP else 'ablation'} on {EACH} (Table~\\ref{{tab:main}}, Fig.~\\ref{{fig:traffic}}), "
    f"reaching {nums(fq25, unit=PCT)} on {DSN}, while FedAvg, a quarter of the way through its schedule, reaches {nums(fa25, unit=PCT)}. "
    + (f"The {WORD[len(ABL)]} ablations come next; the closest, {per_ds_names(second)}, is {nums(lead2)} points behind. " if ABL_NEXT else
       S_QTOP if Q_TOP else
       f"The closest ablation, {per_ds_names(second)}" + (", whose schedule also ends within this budget," if set(second) == {'quarter'} else '')
       + f" is {nums(lead2)} points behind"
       + ((" (\\fq{} is ahead in " + andlist(WORD[sum(x > 0 for x in pc(ds, 'fp16_64', 'quarter', '0.25')['diffs'])] for ds in DSP) + " of five pairs)")
          if set(second) == {'quarter'} else '') + ". ") +
    f"The strongest baseline ({per_ds_names(best_base)}) trails by {nums(leadb)} points, and {dst_text}. "
    + ('' if HAVEQ else
       f"Against FP16 alone, \\fq{{}} gains {nums([tdiff(ds, 'fp16_64', 'fp16', '0.25') for ds in DSP])} points at 25\\% over five paired seeds"
       + (f" (95\\% intervals {andlist(ci(c) for c in v25)})" if len(DSP) <= 2 else '') +
       f", and all five differences are positive on {EACH} ($p=0.0625$, the smallest possible). ")
    + s50 + s8.rstrip()
)
assert all(c['ci'][0] > 0 for c in v25)

# ------------------------------------------------------------------ ablations and final accuracy (paired vs FedAvg)
pf = {m: [pc(ds, m, 'fedavg', 'final') for ds in DSP] for m in ['fp16', 'less_frequent', 'fp16_64', 'matched_fp16']}
single_max = max(abs(c['mean']) for m in ('fp16', 'less_frequent') for c in pf[m])
fq_fa = [c['mean'] for c in pf['fp16_64']]
fq_fa_zero = all(c['ci'][0] <= 0 <= c['ci'][1] for c in pf['fp16_64'])
mf_ratio = [100 * g(ds, 'matched_fp16')['ratio']['mean'] for ds in DSP]
fq_mf = [pc(ds, 'fp16_64', 'matched_fp16', 'final') for ds in DSP]
assert all(c['mean'] > 0 for c in fq_mf)
mf_sig = [NAME[ds] for ds, c in zip(DSP, fq_mf) if c['ci'][0] > 0]
within = max(abs(x) for x in fq_fa)
below = [x for x in fq_fa if x < 0]
above = [(ds, x) for ds, x in zip(DSP, fq_fa) if x > 0]
max_below = max((-x for x in below), default=0.0)
fq_fa_excl = [NAME[ds] for ds, c in zip(DSP, pf['fp16_64']) if not (c['ci'][0] <= 0 <= c['ci'][1])]
# how the final-accuracy comparison with FedAvg is worded in the abstract and conclusion
if not above:
    final_phrase = f"within {within:.2f} points of FedAvg's"
elif not below:
    final_phrase = f"at least FedAvg's"
else:
    final_phrase = (f"at most {max_below:.2f} points below FedAvg's" +
                    (f" and {above[0][1]:.2f} points above it on {NAME[above[0][0]]}" if len(above) == 1 else
                     f" and above it on {andlist(NAME[d] for d, _ in above)}"))
FACTS['final_phrase'] = final_phrase
FACTS.update(single_halving_final_max=single_max, fq_minus_fedavg_final=fq_fa, fq_minus_mf_final=[c['mean'] for c in fq_mf], within=within)
DROP_ABL = True     # six-page limit: the final-accuracy table is replaced by the numbers in this paragraph
npair = {c['n'] for m in pf for c in pf[m]}
assert len(npair) == 1, npair
npair = npair.pop()
pair_phrase = 'five seeds' if npair == 5 else 'the seeds shared with FedAvg (52--54)'
FACTS['fedavg_pairs'] = npair
S_QUARTER, Q_BEHIND = '', False
if HAVEQ:
    q_fa = [pc(ds, 'quarter', 'fedavg', 'final') for ds in DSP]            # quarter rounds alone minus FedAvg (final, five pairs)
    fq_q = [pc(ds, 'fp16_64', 'quarter', 'final') for ds in DSP]           # FedQuarter minus quarter rounds alone
    assert all(c['n'] == 5 for c in q_fa + fq_q)
    q_ratio = [100 * g(ds, 'quarter')['ratio']['mean'] for ds in DSP]
    q_rounds = {ds: g(ds, 'quarter')['rounds'] for ds in DSP}
    assert all(q_rounds[ds] == [rounds_of(ds) // 4] for ds in DSP), q_rounds
    Q_BEHIND = all(tdiff(ds, 'fp16_64', 'quarter', 'final') > 0 for ds in DSP)
    fq_q_excl = [NAME[ds] for ds, c in zip(DSP, fq_q) if c['ci'][0] > 0]
    q_fa_d = [tdiff(ds, 'quarter', 'fedavg', 'final') for ds in DSP]
    if Q_BEHIND and all(x < 0 for x in q_fa_d):
        S_QUARTER = (f". Halving the rounds twice instead (quarter rounds alone, {rng(q_ratio, 0)}\\% of FedAvg's traffic) ends {nums([-x for x in q_fa_d])} points "
                     f"below FedAvg and {nums([tdiff(ds, 'fp16_64', 'quarter', 'final') for ds in DSP])} points below \\fq{{}}"
                     + (f" (the interval excludes zero on {andlist(fq_q_excl)})" if fq_q_excl and len(fq_q_excl) < len(DSP) else
                        (' (every interval excludes zero)' if fq_q_excl else ' (no interval excludes zero)')))
    else:
        S_QUARTER = (f". Halving the rounds twice instead (quarter rounds alone, {rng(q_ratio, 0)}\\% of FedAvg's traffic) ends "
                     + andlist(f"{signed(x)} points from FedAvg's final accuracy on {NAME[ds]}" for ds, x in zip(DSP, q_fa_d))
                     + " and " + andlist(f"{signed(-tdiff(ds, 'fp16_64', 'quarter', 'final'))} from \\fq{{}}'s" for ds in DSP))
    FACTS.update(quarter_minus_fedavg_final=[c['mean'] for c in q_fa], fq_minus_quarter_final=[c['mean'] for c in fq_q], quarter_ratio=q_ratio,
                 quarter_behind_fq_final=Q_BEHIND)
res_abl = (
    f"Each halving alone sends half of FedAvg's traffic and changes the final accuracy by at most {single_max:.2f} points "
    f"(paired over {pair_phrase}). Together, in \\fq{{}}, they send a quarter, and its final accuracy differs from FedAvg's "
    f"({nums([shown(g(ds, 'fedavg')['final']['mean']) for ds in DSP], unit=PCT)}) by "
    f"{andlist(signed(x) for x in fq_fa)} points on {DSN}" +
    (f", with {'both' if len(DSP) == 2 else 'all'} 95\\% intervals containing zero" if fq_fa_zero else
     f"; the 95\\% interval excludes zero only on {andlist(fq_fa_excl)}" if len(fq_fa_excl) < len(DSP) else ", with every interval excluding zero")
    + S_QUARTER +
    f". Replacing the round halving with a sparse uplink (Matched-EF with an FP16 downlink) raises the traffic to {rng(mf_ratio, 0)}\\% of FedAvg's, "
    f"and this variant ends {nums([tdiff(ds, 'fp16_64', 'matched_fp16', 'final') for ds in DSP])} points below \\fq{{}} over five paired seeds"
    + (f" (the interval excludes zero on {andlist(mf_sig)})" if mf_sig and len(mf_sig) < len(DSP) else (' (all intervals exclude zero)' if mf_sig else '')) +
    (". Halving the precision thus cost less accuracy than halving the rounds again, and halving the rounds less than sparsifying the uplink."
     if Q_BEHIND else ". Halving the rounds thus kept more accuracy than sparsifying the uplink.")
)

# ------------------------------------------------------------------ 8-bit study
res_int8 = '\\PH'
if HAVE8:
    r8 = [100 * g(ds, 'int8up_64')['ratio']['mean'] for ds in DS8]
    r2 = [100 * g(ds, 'int8_2way')['ratio']['mean'] for ds in DS8]
    fin8 = [pc(ds, 'int8up_64', 'fp16_64', 'final') for ds in DS8]          # FedQuarter-8 minus FedQuarter
    fin8_excl = [NAME[ds] for ds, c in zip(DS8, fin8) if not (c['ci'][0] <= 0 <= c['ci'][1])]
    two_fa = [pc(ds, 'int8_2way', 'fedavg', 'final') for ds in DS8]         # stateful 8-bit minus FedAvg
    two_fq = [tdiff(ds, 'int8_2way', 'fp16_64', '0.25') for ds in DS8]     # displayed, at 25%
    two_fq_c = [pc(ds, 'fp16_64', 'int8_2way', '0.25') for ds in DS8]
    wins = [sum(x < 0 for x in c['diffs']) for c in two_fq_c]               # pairs in which the 8-bit scheme leads
    excl2 = [NAME[ds] for ds, c in zip(DS8, two_fq_c) if c['ci'][1] < 0]
    assert all(x > 0 for x in two_fq), two_fq
    nk = 10                                                                   # N/K at the scale check's 10% participation
    sync = (nk + 1) * st.mean(g(ds, 'int8_2way')['ratio']['mean'] for ds in DS8) / 2
    FACTS.update(fq8_ratio=r8, int8_2way_ratio=r2, fq8_minus_fq_final=[c['mean'] for c in fin8],
                 int8_2way_minus_fedavg_final=[c['mean'] for c in two_fa], int8_2way_minus_fq_25=two_fq,
                 int8_2way_pair_wins_25=wins, int8_sync_cost_at_10pct=sync)
    S_FEDPAQ = ''
    if HAVEP:
        p_ratio = [100 * g(ds, 'fedpaq')['ratio']['mean'] for ds in DSP]
        p_down = [100 * g(ds, 'fedpaq')['down_share']['mean'] for ds in DSP]
        p8 = [pc(ds, 'int8up_64', 'fedpaq', 'final') for ds in DSP]         # FedQuarter-8 minus FedPAQ (shared seeds 52-54)
        assert all(c['n'] == 3 for c in p8)
        p25 = [tdiff(ds, 'fp16_64', 'fedpaq', '0.25') for ds in DSP]       # displayed, at 25%
        assert all(x > 0 for x in p25), p25
        p_runs = [r for r in main_runs if r['method'] == 'fedpaq']
        p_frac = [budget_round(r, 0.25) / r['curve'][-1][0] for r in p_runs]
        p_close = max(abs(c['mean']) for c in p8)
        S_FEDPAQ = (f"FedPAQ~\\cite{{reisizadeh2020fedpaq}} uploads the same 8-bit code but downloads the 32-bit model, so it sends {rng(p_ratio, 1)}\\% of FedAvg's "
                    f"traffic, {rng(p_down, 0)}\\% of it downstream. Its final accuracy is within {p_close:.2f} points of \\fq{{}}-8's (three paired seeds), "
                    + (f"but its 32-bit downloads bring it to the 25\\% budget after {rng([100 * x for x in p_frac], 0)}\\% of its rounds, "
                       "before its rate has fully decayed, so it trails \\fq{} there (Table~\\ref{tab:main}). "
                       if all(b == 'fedpaq' for b in best_base) else
                       f"but it reaches the 25\\% budget after {rng([100 * x for x in p_frac], 0)}\\% of its rounds and trails \\fq{{}} there by {nums(p25)} points. "))
        FACTS.update(fedpaq_ratio=p_ratio, fedpaq_down=p_down, fq8_minus_fedpaq_final=[c['mean'] for c in p8], fq_minus_fedpaq_25=p25,
                     fedpaq_budget_fraction=p_frac)
    res_int8 = (
        "Since halving the precision cost no measurable accuracy, we also tried 8 bits ($D_8$ in (1))"
        + ("" if DS8 == DSP else f" and ran both 8-bit configurations, with the same tuning and five seeds, on {DSN8}") + ". "
        f"\\fq{{}}-8 is stateless like \\fq{{}} and sends "
        f"{rng(r8, 1)}\\% of FedAvg's traffic. Its final accuracy differs from \\fq{{}}'s by {andlist(signed(c['mean']) for c in fin8)} points on {DSN8} "
        "(paired over five seeds; " + ("all intervals contain zero" if not fin8_excl else f"the interval excludes zero on {andlist(fin8_excl)}") + "). "
        + S_FEDPAQ +
        "The downlink is harder: a server that rounded its model to 8 bits every round would lose all updates below half a "
        "quantization step. The stateful scheme instead sends the error-compensated change of the server model against a reference every client keeps, "
        "as bidirectional compressors do~\\cite{tang2019doublesqueeze,philippenko2020artemis}, with 8-bit uploads and the full schedule. "
        f"It sends {rng(r2, 1)}\\% of FedAvg's traffic and ends within {max(abs(c['mean']) for c in two_fa):.2f} points of FedAvg's final accuracy. At the 25\\% "
        f"budget it is {nums(two_fq)} points more accurate than \\fq{{}} (ahead in {andlist(WORD[w] for w in wins)} of five pairs"
        + (f"; the interval excludes zero on {andlist(excl2)}" if excl2 and len(excl2) < len(DSP) else ('; every interval excludes zero' if excl2 else '')) + "). "
        "The price is client state: every client must apply every broadcast change, so with $K$ of $N$ clients active the server must either send each change to all "
        f"$N$, at about $(N/K+1)/8$ of FedAvg's traffic ({sync:.1f} times FedAvg's at the 10\\% participation of Section~\\ref{{sec:scale}}), or keep a reference "
        "per client and send catch-up changes. \\fq{} and \\fq{}-8 need neither."
    )

# ------------------------------------------------------------------ scale check
SCALE_RATE = ''
_src = REV / 'addendum_scale_ratecheck' / 'index.json'
if _src.exists():
    _r = json.loads(_src.read_text())
    assert len(_r) == 1 and _r[0]['status'] in ('completed', 'numerical_failure'), _r
    _r = _r[0]
    _best = max(r['validation_score'] for r in json.loads((REV / 'scale_tune' / 'index.json').read_text()))
    if _r['status'] == 'numerical_failure':
        SCALE_RATE = ', and 0.3 diverged there'
    else:
        _d = 100 * (_r['validation_score'] - _best)
        SCALE_RATE = (f", and 0.3 scored {abs(_d):.2f} points lower" if _d < 0 else f" (0.3 later scored {_d:.2f} points higher; Section~\\ref{{sec:discussion}})")
    FACTS['scale_rate_below_best'] = _r['status'] == 'completed' and _r['validation_score'] > _best
    FACTS['scale_ratecheck'] = {'status': _r['status'], 'score': _r.get('validation_score'), 'best_grid_score': _best}
need = ['fedavg', 'fp16', 'less_frequent', 'fp16_64', 'fixed10', 'gap_weighted']
have_scale = all(m in SC for m in need)
scale_runs = [r for r in RUNS if r['stage'] == 'scale_main']
if have_scale:
    sc = {m: SC[m] for m in need}
    for m in need:
        assert sc[m]['seeds'] == [92, 93, 94], (m, sc[m]['seeds'])

    def sv(m, k):           # displayed value in the scale table
        return shown(SC[m][k]['mean'])

    def sd(a, b, k):        # displayed difference (same three seeds, so equal to the paired mean up to rounding)
        if f'{a}-{b}|{k}' in SCC:
            c = SCC[f'{a}-{b}|{k}']
        else:
            r = SCC[f'{b}-{a}|{k}']
            c = dict(r, mean=-r['mean'], diffs=[-x for x in r['diffs']], ci=[-r['ci'][1], -r['ci'][0]])
        assert abs(c['mean'] - (SC[a][k]['mean'] - SC[b][k]['mean'])) < 1e-9
        return sv(a, k) - sv(b, k), c
    SCQ = 'quarter' in SC                                   # quarter rounds alone in the scale check (stacking_q.py)
    assert SCQ or not HAVEQ or __import__('os').environ.get('ALLOW_PARTIAL'), 'quarter rounds needs its scale runs'
    if SCQ:
        assert SC['quarter']['seeds'] == [92, 93, 94]
        sc['quarter'] = SC['quarter']
    need_q = need + (['quarter'] if SCQ else [])
    o25 = sorted(need_q, key=lambda m: -sc[m]['b25']['mean'])
    o50 = sorted(need_q, key=lambda m: -sc[m]['b50']['mean'])
    FACTS['scale'] = {m: {k: sc[m][k]['mean'] for k in ('b25', 'b50', 'final', 'ratio', 'retention')} for m in need_q}
    FACTS['scale_order25'] = o25; FACTS['scale_order50'] = o50
    assert o25[0] == 'fp16_64', o25
    for m in ('fp16', 'less_frequent', 'fedavg', 'fixed10', 'gap_weighted') + (('quarter',) if SCQ else ()):
        assert min(SCC[f'fp16_64-{m}|b25']['diffs']) > 0, m
    closest25 = o25[1]                                      # the closest configuration to FedQuarter at 25% (FedQuarter-8 aside)
    assert abs(sc['fp16_64']['ratio']['mean'] - 0.25) < 1e-3
    d_fq, c_fq = sd('fp16_64', 'fedavg', 'final')
    d_half, c_half = sd('less_frequent', 'fedavg', 'final')
    d_fp, c_fp = sd('fp16', 'fedavg', 'final')
    FACTS.update(scale_fq_minus_fedavg_final=d_fq, scale_half_minus_fedavg_final=d_half, scale_fp16_minus_fedavg_final=d_fp)
    res_scale = (
        "The scale check (Table~\\ref{tab:scale}) trains a 3072--1024--1024--100 MLP (4.3M parameters, 17.2\\,MB per dense transfer) on CIFAR-100 with 100 clients, "
        "10\\% active per round, for 100 FedAvg rounds; \\oursgw{} calibrates on the first round's clients. All methods share the rate 0.1, "
        f"the best of $\\{{0.01,0.03,0.1\\}}$ for Fixed-10-EF on the client holdouts{SCALE_RATE}. \\fq{{}} again sends a quarter of FedAvg's traffic, and at the 25\\% budget it beats every baseline and ablation: it reaches "
        f"{sv('fp16_64', 'b25'):.2f}\\%, against {sv(closest25, 'b25'):.2f}\\% for {LABEL[closest25]}, the closest of them, and {sv('fedavg', 'b25'):.2f}\\% for FedAvg, "
        "and every paired difference favors \\fq{}. "
    )
    assert sv(closest25, 'b25') == max(sv(m, 'b25') for m in SC if m not in ('fp16_64', 'int8up_64'))   # "the closest of them"
    if d_fq < 0:
        assert max(c_fq['diffs']) < 0
        res_scale += ("With 10\\% participation, however, halving the rounds also halves how often each client takes part, and the final accuracy suffers. "
                      f"\\fq{{}} ends {-d_fq:.2f} points below FedAvg (all three pairs negative)")
        if SCQ:
            d_q, c_q = sd('quarter', 'fedavg', 'final')
            FACTS['scale_quarter_minus_fedavg_final'] = d_q
        if d_half < -0.5 and max(c_half['diffs']) < 0 and (not SCQ or (d_q < d_half and max(c_q['diffs']) < 0)):
            res_scale += (f", half rounds alone {-d_half:.2f}, and quarter rounds alone {-d_q:.2f}" if SCQ else f" and half rounds alone {-d_half:.2f} points below")
        else:
            res_scale += f", half rounds alone {signed(d_half)} points from it" + (f", quarter rounds alone {signed(d_q)}" if SCQ else '')
        res_scale += (f", while FP16 alone stays within {abs(d_fp):.2f} points." if abs(d_fp) < 0.5 else f", and FP16 alone {signed(d_fp)} points.")
    else:
        res_scale += f"It finishes {d_fq:.2f} points above FedAvg over the three paired seeds."
    best50 = o50[0]
    if best50 == 'fp16':
        d50, _ = sd('fp16', 'fp16_64', 'b50')
        res_scale += f" At the 50\\% budget FP16 alone is the most accurate, {d50:.2f} points ahead of \\fq{{}}"
        d10, c10 = sd('fp16_64', 'fixed10', 'b50')
        if min(c10['diffs']) < 0 < max(c10['diffs']):
            res_scale += f", which is level with Fixed-10-EF there ({signed(d10)}, with paired differences of both signs)."
        elif d10 > 0:
            res_scale += f", which still leads Fixed-10-EF by {d10:.2f} points."
        else:
            res_scale += f", which trails Fixed-10-EF by {-d10:.2f} points."
    else:
        res_scale += f" At the 50\\% budget {LABEL[best50]} is the most accurate."
    if 'int8up_64' in SC:
        q8 = SC['int8up_64']
        assert q8['seeds'] == [92, 93, 94]
        d8, c8 = sd('int8up_64', 'fp16_64', 'b25')
        dfin8, cfin8 = sd('int8up_64', 'fp16_64', 'final')
        FACTS.update(scale_fq8=dict(b25=q8['b25']['mean'], final=q8['final']['mean'], ratio=q8['ratio']['mean']),
                     scale_fq8_minus_fq_b25=d8, scale_fq8_minus_fq_final=dfin8)
        n8 = sum(x > 0 for x in c8['diffs'])
        others8 = [m for m in need_q if m != 'fp16_64']
        ahead8 = all(min(SCC[f'int8up_64-{m}|b25']['diffs']) > 0 if f'int8up_64-{m}|b25' in SCC else max(SCC[f'{m}-int8up_64|b25']['diffs']) < 0 for m in others8)
        FACTS['scale_fq8_ahead_of_all_baselines'] = ahead8
        if not COMPACT:
            res_scale += (f" \\fq{{}}-8 ({100 * q8['ratio']['mean']:.1f}\\% of FedAvg's traffic) reaches {shown(q8['b25']['mean']):.2f}\\% at 25\\%, "
                          f"{signed(d8)} points from \\fq{{}} ({WORD[n8] if n8 else 'none'} of three pairs {'favor' if n8 != 1 else 'favors'} it)"
                          + (", and it is ahead of every baseline and ablation in each pair." if ahead8 else '.'))
    FACTS['scale_contrasts'] = {k: SCC[k]['mean'] for k in SCC}
else:
    res_scale = '\\PH'
    print('SCALE INCOMPLETE:', [m for m in need if m not in SC])

# ------------------------------------------------------------------ traffic to the protocol's accuracy targets (Table: target)
TGT = json.loads((REV / 'protocol.json').read_text())['targets']
BASELINES = ['fedavg', 'fedprox', 'scaffold', 'prior', 'dgc', 'fixed_topk', 'fixed10', 'scheduled_topk_ef', 'fixed_matched', 'gap_sample',
             'gap_weighted', 'feddst', 'feddst80'] + (['fedpaq'] if HAVEP else [])


def tt(ds, m, t):            # mean MiB to target over the seeds of Table I; None if a seed failed or never reached it
    e = S.get(f'{ds}|{m}')
    v = e and e['to_target_mib'].get(str(t))
    return v['mean'] if v else None


T_DS = {ds: max(t for t in TGT[ds] if tt(ds, 'fedavg', t) is not None) for ds in DSP}   # highest target every FedAvg seed reaches
best_b = {}
for ds in DSP:
    c = [(tt(ds, m, T_DS[ds]), m) for m in BASELINES if m != 'fedavg' and tt(ds, m, T_DS[ds]) is not None]
    best_b[ds] = min(c)[1]
T_SC = None
if have_scale:
    T_SC = max(int(t) for t, v in SC['fedavg']['to_target_gib'].items() if v)
    sc_t = lambda m: (SC[m]['to_target_gib'][str(T_SC)] or {}).get('mean') if m in SC else None
    sc_c = [(sc_t(m), m) for m in BASELINES if m != 'fedavg' and sc_t(m) is not None]
    best_sc = min(sc_c)[1]
TCOLS = [('fedavg', 'FedAvg'), ('fp16', 'FP16'), ('less_frequent', 'Half')] + ([('quarter', 'Quarter')] if HAVEQ else []) + [
         ('fp16_64', '\\textbf{\\fq{}}'), ('int8up_64', '\\textbf{\\fq{}-8}'), ('best', 'Best$^\\ddagger$')]
trow_txt = []
for ds in DSP:
    vals = [tt(ds, best_b[ds] if m == 'best' else m, T_DS[ds]) for m, _ in TCOLS]
    assert all(v is not None for v in vals), (ds, vals)
    lo = min(vals)
    trow_txt.append(' & '.join([f"{SHORT[ds]} ({T_DS[ds]}\\%)"] + [('\\textbf{%.1f}' if v == lo else '%.1f') % v for v in vals]) + '\\\\')
T_MISSING = []
if have_scale:
    vals = [sc_t(best_sc if m == 'best' else m) for m, _ in TCOLS]
    T_MISSING = [m for (m, _), v in zip(TCOLS, vals) if v is None]          # a seed that never reaches the target (or a run not yet done)
    assert set(T_MISSING) <= {'quarter'} and (not T_MISSING or 'quarter' in SC or __import__('os').environ.get('ALLOW_PARTIAL')), T_MISSING
    lo = min(v for v in vals if v is not None)
    trow_txt.append('\\midrule\n' + ' & '.join([f"Scale ({T_SC}\\%), GiB"] + [('--' if v is None else ('\\textbf{%.2f}' if v == lo else '%.2f') % v) for v in vals]) + '\\\\')
full = {ds: S[f'{ds}|fedavg']['mib']['mean'] for ds in DSP}
cap_t = ("Two-way traffic (MiB) until test accuracy first reaches the highest preset target that every FedAvg seed reaches; "
         "mean over the seeds of Table~\\ref{tab:main}, least in bold. " + ("FP16, Half, Quarter: FP16, half rounds, quarter rounds only. " if HAVEQ else
         "FP16, Half: FP16 only, half rounds only. ") + "Full FedAvg runs send "
         + andlist(f"{full[ds]:,.0f}" for ds in DSP) + " MiB" + (f" ({SC['fedavg']['mib']['mean'] / 1024:.1f}\\,GiB in the scale check)" if have_scale else '')
         + "." + (" --: not reached by every seed." if T_MISSING and 'quarter' in SC else '') + " $^\\ddagger$Least-traffic baseline by row: " + ', '.join([LABEL[best_b[ds]] for ds in DSP] + ([LABEL[best_sc]] if have_scale else [])) + ".")
table_target = ("\\begin{table}[t]\n\\centering\n\\caption{" + cap_t + "}\n\\label{tab:target}\n\\scriptsize\n\\setlength{\\tabcolsep}{" + ('2.1pt' if HAVEQ else '2.6pt') + "}\n"
                "\\begin{tabular}{@{}l" + 'r' * len(TCOLS) + "@{}}\n\\toprule\n" + ' & '.join(['Dataset (target)'] + [lab for _, lab in TCOLS]) + "\\\\\n\\midrule\n"
                + '\n'.join(trow_txt) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}")
fac_fa = [tt(ds, 'fedavg', T_DS[ds]) / tt(ds, 'fp16_64', T_DS[ds]) for ds in DSP]
fac_q8 = [tt(ds, 'fedavg', T_DS[ds]) / tt(ds, 'int8up_64', T_DS[ds]) for ds in DSP]
fac_bb = [tt(ds, best_b[ds], T_DS[ds]) / tt(ds, 'fp16_64', T_DS[ds]) for ds in DSP]
fac_2w = [tt(ds, 'fedavg', T_DS[ds]) / tt(ds, 'int8_2way', T_DS[ds]) for ds in DSP]
assert all(x > 1 for x in fac_fa + fac_q8 + fac_bb)
order_t = {ds: sorted([m for m, _ in TCOLS if m != 'best'], key=lambda m: tt(ds, m, T_DS[ds]) if tt(ds, m, T_DS[ds]) is not None else 1e18) for ds in DSP}
fq_first_nb = all(min((tt(ds, m, T_DS[ds]) or 1e18) for m in OLD if m != 'fp16_64') > tt(ds, 'fp16_64', T_DS[ds]) for ds in DSP)
below_fq = {ds: sorted(m for m in CONFIGS if tt(ds, m, T_DS[ds]) is not None and tt(ds, m, T_DS[ds]) < tt(ds, 'fp16_64', T_DS[ds])) for ds in DSP}
only8 = all(set(v) == set(INT8) for v in below_fq.values())
FACTS['target_below_fq'] = below_fq
FACTS.update(target_pct=T_DS, target_best_baseline=best_b, target_fac_fedavg=fac_fa, target_fac_fq8=fac_q8, target_fac_best=fac_bb, target_fac_2way=fac_2w,
             target_order=order_t, target_fq_first_among_old=fq_first_nb)
rng1 = lambda xs: f"{min(xs):.1f}" if f"{min(xs):.1f}" == f"{max(xs):.1f}" else f"{min(xs):.1f}--{max(xs):.1f}"
assert fq_first_nb
res_target = ("Table~\\ref{tab:target} counts the bytes each method sends before it first reaches an accuracy target fixed before these runs. \\fq{} needs "
              f"{rng1(fac_fa)} times less traffic than FedAvg and {rng1(fac_bb)} times less than the least-traffic baseline"
              + (f"; only \\fq{{}}-8 and the stateful 8-bit scheme need less, {rng1(fac_q8)} and {rng1(fac_2w)} times less than FedAvg." if only8 else
                 f", and \\fq{{}}-8 needs {rng1(fac_q8)} times less than FedAvg."))
if have_scale:
    f_sc = sc_t('fedavg') / sc_t('fp16_64')
    nxt = [int(t) for t in sorted(SC['fedavg']['to_target_by_seed'], key=float) if int(t) > T_SC][0]
    fa_n = sum(v is not None for v in SC['fedavg']['to_target_by_seed'][str(nxt)].values())
    fq_n = sum(v is not None for v in SC['fp16_64']['to_target_by_seed'][str(nxt)].values())
    res_target += (f" In the scale check, \\fq{{}} reaches {T_SC}\\% with {f_sc:.1f} times less traffic than FedAvg, but "
                   + (f"none of its seeds reaches {nxt}\\%" if fq_n == 0 else f"only {WORD[fq_n]} of its seeds reach {nxt}\\%")
                   + f", which {WORD[fa_n]} of the three FedAvg seeds do.")
    FACTS.update(target_scale=T_SC, target_scale_fac=f_sc, target_scale_next=[nxt, fa_n, fq_n])
print('TARGET TEXT:', res_target)

# ------------------------------------------------------------------ rate sensitivity: grayscale reruns at 0.3 (rate03.py)
SENS, SENSC, SHIFT = R.get('sensitivity', {}), R.get('sensitivity_contrasts', {}), R.get('sensitivity_shift', {})
SENS_M = ['fp16_64', 'int8up_64', 'fp16', 'less_frequent', 'matched_fp16', 'int8_2way', 'fedavg', 'fixed_matched', 'fixed10']
SENS_DS = [ds for ds in DSP if ds in GRAY]
if HAVEQ and SENS_DS and all(f'{ds}|quarter' in SENS for ds in SENS_DS):
    SENS_M = SENS_M + ['quarter']
assert not HAVEQ or 'quarter' in SENS_M or __import__('os').environ.get('ALLOW_PARTIAL'), 'quarter rounds needs its rate-0.3 rerun'
have_sens = bool(SENS_DS) and all(f'{ds}|{m}' in SENS for ds in SENS_DS for m in SENS_M)
res_rate, table_rate = '\\PH', ''
if have_sens:
    for ds in SENS_DS:
        for m in SENS_M:
            e = SENS[f'{ds}|{m}']
            assert e['seeds'] == [52, 53, 54, 55, 56] and not e['failed_seeds'] and e['lr'] == [0.3], (ds, m, e['seeds'], e['failed_seeds'])

    def sb(ds, m, f):
        e = SENS[f'{ds}|{m}']
        return e['final']['mean'] if f == 'final' else e['budget'][f]['mean']

    def sdf(ds, a, b, f):        # displayed difference in Table IV
        return shown(sb(ds, a, f)) - shown(sb(ds, b, f))

    def spc(ds, a, b, f):        # paired contrast a - b at 0.3
        if f'{ds}|{a}-{b}|{f}' in SENSC:
            c = SENSC[f'{ds}|{a}-{b}|{f}']
        else:
            r = SENSC[f'{ds}|{b}-{a}|{f}']
            c = dict(r, mean=-r['mean'], diffs=[-x for x in r['diffs']], ci=[-r['ci'][1], -r['ci'][0]])
        assert 'mean' in c and c['n'] == 5, (ds, a, b, f)
        return c

    OLD_S = [m for m in SENS_M if m not in INT8]
    rk = {(ds, f): sorted(SENS_M, key=lambda m: -sb(ds, m, f)) for ds in SENS_DS for f in ('0.25', '0.5', 'final')}
    rk_old = {(ds, f): sorted(OLD_S, key=lambda m: -sb(ds, m, f)) for ds in SENS_DS for f in ('0.25', '0.5', 'final')}
    shift25 = {m: [SHIFT[f'{ds}|{m}|0.25']['mean'] for ds in SENS_DS] for m in SENS_M}
    shiftF = {m: [SHIFT[f'{ds}|{m}|final']['mean'] for ds in SENS_DS] for m in SENS_M}
    FACTS['rate03'] = {'b25': {f'{ds}|{m}': sb(ds, m, '0.25') for ds in SENS_DS for m in SENS_M},
                       'b50': {f'{ds}|{m}': sb(ds, m, '0.5') for ds in SENS_DS for m in SENS_M},
                       'final': {f'{ds}|{m}': sb(ds, m, 'final') for ds in SENS_DS for m in SENS_M},
                       'rank25': {ds: rk[(ds, '0.25')] for ds in SENS_DS}, 'rank50': {ds: rk[(ds, '0.5')] for ds in SENS_DS},
                       'rank_final': {ds: rk[(ds, 'final')] for ds in SENS_DS},
                       'shift25': shift25, 'shift_final': shiftF}
    print('RATE03 FACTS', json.dumps(FACTS['rate03'], indent=0)[:3000])
    # Table IV: means only (one column); bold = best budget value per column
    best_s = {(ds, f): rk[(ds, f)][0] for ds in SENS_DS for f in ('0.25', '0.5')}
    sd_max = max(SENS[f'{ds}|{m}'][k]['sd'] if k == 'final' else SENS[f'{ds}|{m}']['budget'][k]['sd']
                 for ds in SENS_DS for m in SENS_M for k in ('0.25', '0.5', 'final'))
    rows_s = []
    for key, label in [('fp16_64', '\\textbf{\\fq{} (ours)}'), ('int8up_64', '\\textbf{\\fq{}-8 (ours)}'), ('fp16', 'FP16 only'), ('less_frequent', 'Half rounds only'),
                       ('quarter', 'Quarter rounds only'), ('matched_fp16', 'Matched-EF + FP16 down'), ('int8_2way', '8-bit two-way'), ('fedavg', 'FedAvg'),
                       ('fixed_matched', 'Matched-EF'), ('fixed10', 'Fixed-10-EF')]:
        if key not in SENS_M:
            continue
        cells = [label]
        for ds in SENS_DS:
            for f in ('0.25', '0.5', 'final'):
                v = f"{sb(ds, key, f):.2f}"
                cells.append('\\textbf{' + v + '}' if f != 'final' and best_s[(ds, f)] == key else v)
        rows_s.append(' & '.join(cells) + '\\\\')
    FACTS['rate03_sd_max'] = sd_max
    # ---- text
    first_old = [ds for ds in SENS_DS if rk_old[(ds, '0.25')][0] == 'fp16_64']
    gain_all = [shown(sb(ds, m, '0.25')) - shown(bud(ds, m, '0.25')) for m in SENS_M for ds in SENS_DS]   # displayed: Table IV minus Table I
    assert all(x > 0 for x in gain_all), gain_all
    fq_gain = [shown(sb(ds, 'fp16_64', '0.25')) - shown(bud(ds, 'fp16_64', '0.25')) for ds in SENS_DS]
    t = (f"At rate 0.3 (five seeds), every configuration improves at the 25\\% budget, by {rng(gain_all)} points; \\fq{{}} gains "
         f"{nums(fq_gain)} points and reaches {nums([shown(sb(ds, 'fp16_64', '0.25')) for ds in SENS_DS], unit=PCT)} on {andlist(NAME[d] for d in SENS_DS)}. ")
    if len(first_old) == len(SENS_DS):
        sec = [rk_old[(ds, '0.25')][1] for ds in SENS_DS]
        lead = [sdf(ds, 'fp16_64', s2, '0.25') for ds, s2 in zip(SENS_DS, sec)]
        wins = [sum(x > 0 for x in spc(ds, 'fp16_64', s2, '0.25')['diffs']) for ds, s2 in zip(SENS_DS, sec)]
        names2 = [LABEL[s2] for s2 in sec]
        t += ("Among the configurations without 8-bit packets, \\fq{} is again the most accurate at that budget. It leads "
              + (f"{names2[0]} by {nums(lead)} points" if len(set(names2)) == 1 else
                 "the runner-up (" + andlist(f"{n} on {NAME[ds]}" for n, ds in zip(names2, SENS_DS)) + f") by {nums(lead)} points")
              + f" (ahead in {andlist(WORD[w] for w in wins)} of five pairs)" + ". ")
    else:
        other = [ds for ds in SENS_DS if ds not in first_old]
        t += ("Among the configurations without 8-bit packets, \\fq{} is the most accurate at that budget only on " + andlist(NAME[d] for d in first_old) + "; on "
              + andlist(f"{NAME[d]} {LABEL[rk_old[(d, '0.25')][0]]} leads it by {sdf(d, rk_old[(d, '0.25')][0], 'fp16_64', '0.25'):.2f} points" for d in other) + ". ")
    q8 = [spc(ds, 'int8up_64', 'fp16_64', '0.25') for ds in SENS_DS]
    q8_d = [sdf(ds, 'int8up_64', 'fp16_64', '0.25') for ds in SENS_DS]
    q8_excl = [NAME[ds] for ds, c in zip(SENS_DS, q8) if not (c['ci'][0] <= 0 <= c['ci'][1])]
    t8 = (f"\\fq{{}}-8 stays within {max(abs(x) for x in q8_d):.2f} points of \\fq{{}} ({andlist(signed(x) for x in q8_d)}"
          + (f"; the interval narrowly excludes zero on {andlist(q8_excl)}" if q8_excl and all(min(abs(c['ci'][0]), abs(c['ci'][1])) < 0.01 for c in q8 if not (c['ci'][0] <= 0 <= c['ci'][1]))
             else (f"; the interval excludes zero on {andlist(q8_excl)}" if q8_excl else "; every interval contains zero")) + "), and the stateful 8-bit scheme is ")
    d2 = [sdf(ds, 'int8_2way', 'fp16_64', '0.25') for ds in SENS_DS]
    t8 += (f"{nums(d2)} points above it" if all(x > 0 for x in d2) else
           andlist(f"{abs(x):.2f} points {'above' if x > 0 else 'below'} it on {NAME[ds]}" for ds, x in zip(SENS_DS, d2))) + ". "
    t += '' if COMPACT else t8
    fp50 = [sdf(ds, 'fp16', 'fp16_64', '0.5') for ds in SENS_DS]
    fqfa = [spc(ds, 'fp16_64', 'fedavg', 'final') for ds in SENS_DS]
    fqfa_zero = [NAME[ds] for ds, c in zip(SENS_DS, fqfa) if c['ci'][0] <= 0 <= c['ci'][1]]
    by50 = (f"by {fp50[0]:.2f} points on both tasks" if len({f'{x:.2f}' for x in fp50}) == 1 else f"by {nums(fp50)} points")
    t += ((f"At 50\\%, FP16 alone again leads \\fq{{}}, {by50}. " if all(x > 0 for x in fp50) else
           f"At 50\\%, FP16 alone and \\fq{{}} differ by {andlist(signed(x) for x in fp50)} points. ")
          + ('' if COMPACT else
             f"The final accuracy of \\fq{{}} differs from FedAvg's by {andlist(signed(sdf(ds, 'fp16_64', 'fedavg', 'final')) for ds in SENS_DS)} points over five paired seeds"
             + (" (both intervals contain zero)" if len(fqfa_zero) == len(SENS_DS) else
                (f" (the interval contains zero only on {andlist(fqfa_zero)})" if fqfa_zero else " (no interval contains zero)")) + ". "))
    # does the order at 25% match Table I up to adjacent swaps?
    swaps, reordered = [], False
    for ds in SENS_DS:
        vo = {m: shown(bud(ds, m, '0.25')) for m in SENS_M}
        vn = {m: shown(sb(ds, m, '0.25')) for m in SENS_M}
        o = sorted(SENS_M, key=lambda m: (-vo[m], SENS_M.index(m)))
        n = sorted(SENS_M, key=lambda m: (-vn[m], SENS_M.index(m)))
        k = 0
        while k < len(o):
            if o[k] == n[k]:
                k += 1
            elif k + 1 < len(o) and o[k] == n[k + 1] and o[k + 1] == n[k]:
                swaps.append((ds, tuple(sorted((o[k], o[k + 1]), key=SENS_M.index)), max(abs(vo[o[k]] - vo[o[k + 1]]), abs(vn[o[k]] - vn[o[k + 1]]))))
                k += 2
            else:
                reordered = True
                break
    FACTS['rate03_rank_swaps'] = swaps; FACTS['rate03_reordered'] = reordered
    pairs = {}
    for ds, pr, gap in swaps:
        pairs.setdefault(pr, []).append(ds)
    def pname(pr):
        a_, b_ = (LABEL[x] for x in pr)
        return a_[0].upper() + a_[1:] + ' and ' + b_ if a_[0].isalpha() else a_ + ' and ' + b_
    if reordered:
        t += f"The order of the {WORD[len(SENS_M)]} configurations at the 25\\% budget differs from Table~\\ref{{tab:main}}."
    elif not swaps:
        t += f"The {WORD[len(SENS_M)]} configurations rank at the 25\\% budget exactly as in Table~\\ref{{tab:main}}."
    else:
        gapmax = max(gap for _, _, gap in swaps)
        t += (f"Apart from swaps between configurations within {gapmax:.2f} points of each other"
              + ('' if COMPACT else ' (' + '; '.join(f"{pname(pr)} on {'both tasks' if len(v) == len(SENS_DS) else andlist(NAME[d] for d in v)}" for pr, v in pairs.items()) + ')')
              + f", the {WORD[len(SENS_M)]} configurations rank at the 25\\% budget as in Table~\\ref{{tab:main}}.")
    res_rate = t
    FACTS.update(rate03_first_old=first_old, rate03_fq8_minus_fq=q8_d, rate03_fp16_minus_fq_50=fp50,
                 rate03_fq_minus_fedavg_final=[c['mean'] for c in fqfa], rate03_gain25=gain_all)
    DROP_RATE_TABLE = True      # six-page limit: the text carries the comparisons; all cells are in the evidence bundle
    table_rate = '' if DROP_RATE_TABLE else ("\\begin{table}[t]\n\\centering\n\\caption{Grayscale tasks at rate 0.3, the best rate of the extended grid for every configuration listed "
                  "(Section~\\ref{sec:setup}): test accuracy (\\%, mean over seeds 52--56; SD at most " + f"{math.ceil(100 * sd_max) / 100:.2f}" +
                  ") at the 25\\% and 50\\% budgets and at the end; best budget value per column in bold.}\n\\label{tab:rate}\n\\scriptsize\n"
                  "\\setlength{\\tabcolsep}{2.4pt}\n\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{MNIST} & \\multicolumn{3}{c}{Fashion-MNIST}\\\\\n"
                  "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nMethod & 25\\% & 50\\% & Final & 25\\% & 50\\% & Final\\\\\n\\midrule\n" + '\n'.join(rows_s) +
                  "\n\\bottomrule\n\\end{tabular}\n\\end{table}")

# ------------------------------------------------------------------ adaptive uplink alternatives
gwme = {f: [pc(ds, 'gap_weighted', 'fixed_matched', f) for ds in DSP] for f in ('0.25', '0.5')}
assert all(c['mean'] < 0 for f in gwme for c in gwme[f])
allneg = [NAME[ds] for i, ds in enumerate(DSP) if all(max(gwme[f][i]['diffs']) < 0 for f in gwme)]
calib = [100 * g(ds, 'gap_sample')['setup_share']['mean'] for ds in DSP]
gwgs = [abs(pc(ds, 'gap_weighted', 'gap_sample', '0.5')['mean']) for ds in DSP]
cc = R['component_contrasts']['0.1|0.3|gap_weighted-fixed10']
M = R['mechanism']
t0, t10 = M['fmnist|0.0|0.1|0.01'], M['fmnist|10.0|0.1|0.01']
assert t0['seeds'] == t10['seeds']
sd_ratio = t10['final']['sd'] / t0['final']['sd']
gw25 = [tdiff(ds, 'gap_weighted', 'fixed_matched', '0.25') for ds in DSP]
gw50 = [tdiff(ds, 'gap_weighted', 'fixed_matched', '0.5') for ds in DSP]
gwtext = andlist(f'${x:.2f}$' for x in gw25) + ' points at 25\\% and ' + andlist(f'${x:.2f}$' for x in gw50) + ' at 50\\%'
gwtext = andlist(f'{-x:.2f}' for x in gw25) + ' points at 25\\% (' + rng([-x for x in gw50]) + ' at 50\\%'
assert all(x < 0 for x in gw25 + gw50)
res_adapt = (
    "Adaptivity does not help even within the uplink family. Matched-EF keeps \\oursgw{}'s mean share of coordinates but needs neither its calibration "
    f"({rng(calib, 1)}\\% of \\ours{{}}'s traffic) nor its gap field, and it is more accurate at both budgets on {EACH}. Over five paired seeds, \\oursgw{{}} trails it by "
    f"{gwtext}"
    + (f"; all five pairs negative at both budgets on {andlist(allneg) if len(allneg) < len(DSP) else EACH}" if allneg else '') + ")" +
    ('' if COMPACT else f". In a five-seed component study on Fashion-MNIST ($\\alpha=0.1$, 30\\% participation, shared rate), \\oursgw{{}} finished {-cc['mean']:.2f} points below Fixed-10-EF "
    f"(95\\% interval {ci(cc)})") + f". As Proposition~\\ref{{prop:unstable}} predicts, raising $\\tau$ to 10 in a three-seed mechanism study lowered the final accuracy by "
    f"{t0['final']['mean'] - t10['final']['mean']:.2f} points, to ${t10['final']['mean']:.2f}\\pm{t10['final']['sd']:.2f}$\\%, and made the spread across seeds {round(sd_ratio)} times larger"
)
if have_scale and not COMPACT:
    res_adapt += (f". In the scale check its retention fell to {100 * SC['gap_weighted']['retention']['mean']:.1f}\\%, and it finished "
                  f"{-SCC['gap_weighted-fixed10|final']['mean']:.2f} points below Fixed-10-EF.")
else:
    res_adapt += '.'
FACTS.update(gw_minus_me={f: [c['mean'] for c in gwme[f]] for f in gwme}, calibration_share=calib, gw_vs_gs_50=gwgs,
             component=cc['mean'], tau10_drop=t0['final']['mean'] - t10['final']['mean'], tau10_sd_ratio=sd_ratio)

# ------------------------------------------------------------------ stability
def fkind(stage):
    st_ = stage.replace('major_revision/', '')
    if st_ in ('strengthened_study/main', 'strengthened_study/gray/main', 'main') or st_.startswith(('addendum_main', 'addendum8_main', 'addendumq_main', 'addendump_main')):
        return 'main'
    if 'tune' in st_:
        return 'tune'
    if st_ in ('strengthened_study/architecture/main', 'diagnostics', 'forensic_followup'):
        return 'side'
    return 'other'


def fkey(j):
    return j.get('combo') or j.get('variant') or j.get('method')


RATE_STAGES = ('addendum_ratecheck', 'addendum8_ratecheck', 'addendum_ratecheck_b', 'addendum8_ratecheck_b', 'addendum_rate03', 'addendum8_rate03',
               'addendumq_ratecheck', 'addendumq_rate03')
rate_fails = [x for x in R['failures'] if x['stage'].replace('major_revision/', '') in RATE_STAGES]   # reported with the rate check
fails = [x for x in R['failures'] if x['job'].get('dataset') in DSP and x['stage'].replace('major_revision/', '') not in RATE_STAGES]
FACTS['failures_in_scope'] = fails
assert all(fkind(x['stage']) != 'other' for x in fails), [x['stage'] for x in fails]
assert not R['scale_failures']
safe = ['fp16_64', 'fp16', 'less_frequent', 'fedavg', 'fedprox'] + INT8
assert not any(fkey(x['job']) in safe for x in fails)
if not fails:
    res_stab = f"No run on {orlist(NAME[d] for d in DSP)}, tuning runs and the scale check included, diverged, and no FP16 packet overflowed."
else:
    main_f = sorted({(fkey(x['job']), x['job']['dataset'], x['job']['seed']) for x in fails if fkind(x['stage']) == 'main'})
    tune_f = sorted({(fkey(x['job']), x['job']['dataset'], x['job']['lr']) for x in fails if fkind(x['stage']) == 'tune'})
    side_f = sorted({(fkey(x['job']), x['job']['dataset'], x['job']['seed']) for x in fails if fkind(x['stage']) == 'side'})
    planned = {(m, ds): len(set(g(ds, m)['seeds']) | set(g(ds, m)['failed_seeds'])) for m, ds, _ in main_f}
    parts = [f"{LABEL[m]} on {NAME[ds]} (seed {sd_} of {WORD[planned[(m, ds)]]})" for m, ds, sd_ in main_f]
    if side_f:
        assert {m for m, _, _ in side_f} <= {'proposed', 'gap_sample', 'gap_weighted'} and {(ds, sd_) for _, ds, sd_ in side_f} == {('cifar10', 54)}, side_f
        parts.append("both gap-adaptive variants on a CIFAR-10 MLP in a side study (seed 54 of three)")
    lr_top = {GRID['gray' if ds in GRAY else 'cifar'][-1] for _, ds, _ in main_f}
    items = parts + [f"{LABEL[m]}'s tuning run at {lr} on {NAME[ds]}" for m, ds, lr in tune_f]
    res_stab = ("Only " + andlist(items) + (" diverged at the grid rates" if rate_fails else " diverged") + ". No FP16 packet overflowed.")
    print('CHECK STABILITY TEXT:', res_stab)

# ------------------------------------------------------------------ setup paragraphs
fed = {ds: [r for r in main_runs if r['dataset'] == ds and r['method'] == 'fedavg'] for ds in DSP}
for ds in DSP:
    for r in fed[ds]:
        assert (r['num_clients'], r['alpha'], r['participation'], r['local_steps']) == (10, 0.5, 1.0, 32), r['dir']
for r in main_runs:
    man = json.loads((ROOT / r['dir'] / 'manifest.json').read_text())
    assert man['config']['batch_size'] == 128
dims = {ds: fed[ds][0]['d'] for ds in DSP}
rounds = {ds: fed[ds][0]['rounds'] for ds in DSP}
gray = [d for d in DSP if d in GRAY]; cif = [d for d in DSP if d not in GRAY]


def cifname(xs):
    return 'CIFAR-10/100' if len(xs) == 2 else NAME[xs[0]]


data_sents = ['We use ' + andlist(NAME[d] + '~\\cite{' + CITE[d] + '}' for d in DSP) + '.']
data_sents.append("A class-wise Dirichlet allocation ($\\alpha=0.5$) splits each training set among $N=10$ clients, and every client keeps 20\\% of its data "
                  "for tuning; the 10,000 test images are used only for reporting.")
mdl = []
if gray:
    assert len({dims[d] for d in gray}) == 1
    mdl.append(f"For {andlist(NAME[d] for d in gray)} we train an MLP (784--256--256--10; {dims[gray[0]]:,} parameters)")
if cif:
    mdl.append(f"{'for' if gray else 'For'} {cifname(cif)} {'' if gray else 'we train '}a LeNet-5 ({' or '.join(f'{dims[d]:,}' for d in cif)} parameters) with random crops and flips")
data_sents.append((', and ' if len(gray) > 1 else ' and ').join(mdl) + '.')
rr = []
if gray:
    rr.append(f"$T={rounds[gray[0]]}$ rounds on {andlist(NAME[d] for d in gray) if len(gray) == 1 else 'the grayscale tasks'}")
if cif:
    rr.append(f"{rounds[cif[0]]} on {cifname(cif)}" if gray else f"$T={rounds[cif[0]]}$ rounds on {cifname(cif)}")
data_sents.append(f"FedAvg runs $E=32$ SGD steps on minibatches of 128 per round, for {' and '.join(rr)}, with full participation.")
setup_data = ' '.join(data_sents)

# Matched-EF retention equals GA-TopK-GW's mean retention over seeds 52-54
match = []
for ds in DSP:
    gw = [r for r in main_runs if r['dataset'] == ds and r['method'] == 'gap_weighted' and r['seed'] in (52, 53, 54)]
    gw_ret = st.mean(st.mean(r['coords']) for r in gw)
    me = g(ds, 'fixed_matched')['retention']['mean']
    assert abs(gw_ret - me) < 5e-4, (ds, gw_ret, me)
    match.append(f"{100 * me:.1f}\\%" + (f" on {NAME[ds]}" if len(DSP) <= 2 else ''))
setup_matched = (andlist(match) + " over seeds 52--54") if len(DSP) <= 2 else (rng([float(x.rstrip('\\%')) for x in match], 1) + "\\% by dataset, over seeds 52--54")

# tuning grids and exceptions
exc = {}
for ds in DSP:
    grid = GRID['gray' if ds in GRAY else 'cifar']
    for m in CONFIGS:
        if f'{ds}|{m}' not in S:
            continue
        lr = g(ds, m)['lr']
        assert len(lr) == 1 and lr[0] in grid, (ds, m, lr)
        if lr[0] != max(grid):
            exc.setdefault((m, lr[0]), []).append(ds)
FACTS['tuning_exceptions'] = {f'{m}|{lr}': v for (m, lr), v in exc.items()}
grids = []
if gray:
    grids.append(f"$\\{{0.01,0.03,0.1\\}}$ on {andlist(NAME[d] for d in gray) if len(gray) == 1 else 'the grayscale tasks'}")
if cif:
    grids.append(f"$\\{{0.03,0.1,0.3\\}}$ on {cifname(cif)}")
exc_txt = andlist(f"{LABEL[m] if m != 'feddst80' else 'FedDST-80'} on {andlist(NAME[d] for d in v)} ({lr})" for (m, lr), v in sorted(exc.items()))
same_ds = len({tuple(v) for v in exc.values()}) == 1
if same_ds and exc:
    v = next(iter(exc.values()))
    exc_txt = andlist(f"{LABEL[m]} ({lr})" for (m, lr) in sorted(exc)) + f" on {andlist(NAME[d] for d in v)}"
setup_tuning = (f"Each configuration picks its learning rate from {' and '.join(grids)} by the size-weighted client-holdout accuracy after 20 periods of $E$ local "
                "steps (tuning seed 1001). Ties go to the smaller rate, and rates follow a cosine decay to 5\\%. "
                + (f"Every configuration picked the largest candidate except {exc_txt}" if exc else "Every configuration picked the largest candidate"))

# rate check above the grids (ratecheck.py and ratecheck_b.py, summarized by ratecheck_report.py into ratecheck.json)
RCJ = json.loads((REV / 'ratecheck.json').read_text())
RC_M = ['fp16_64', 'int8up_64', 'int8_2way', 'fp16', 'less_frequent', 'matched_fp16', 'fedavg', 'fixed_matched', 'fixed10', 'scheduled_topk_ef']
if any(k.endswith('|quarter') for k in RCJ['configs']):
    RC_M = RC_M + ['quarter']
assert not HAVEQ or 'quarter' in RC_M or __import__('os').environ.get('ALLOW_PARTIAL'), 'quarter rounds needs its rate check'
rc_cfg = {k: v for k, v in RCJ['configs'].items() if k.split('|')[0] in DSP}
assert sorted({k.split('|')[1] for k in rc_cfg}) == sorted(RC_M) and len(rc_cfg) == len(RC_M) * len(DSP)
rc_gray = [ds for ds in DSP if ds in GRAY]
rc_cif = [ds for ds in DSP if ds not in GRAY]
assert all(rc_cfg[f'{ds}|{m}']['steps']['1.0']['status'] == 'numerical_failure' for ds in DSP for m in RC_M)   # 1.0 diverged everywhere
assert all(rc_cfg[f'{ds}|{m}']['best_lr_extended'] == 0.3 for ds in DSP for m in RC_M)                         # 0.3 best on the extended grid
gain03 = [100 * rc_cfg[f'{ds}|{m}']['steps']['0.3']['minus_selected'] for ds in rc_gray for m in RC_M]
assert all(x > 0 for x in gain03)
cal = RCJ['calibration']
cal_gray = max(abs(100 * cal[f'{ds}|fedavg']['difference']) for ds in rc_gray)
cal_cif = [100 * cal[f'{ds}|fedavg']['difference'] for ds in rc_cif]
assert cal_gray < 0.01 and all(abs(100 * cal[k]['difference']) < 0.01 for k in cal if k.split('|')[0] in GRAY)
FACTS.update(ratecheck_gain03_gray=gain03, calibration_gray_max=cal_gray, calibration_cifar=cal_cif)
RC_NAMES = ("\\fq{}, \\fq{}-8, the stateful 8-bit scheme, the " + WORD[len([m for m in ABL if m in RC_M])]
            + " ablations, FedAvg, Matched-EF, Fixed-10-EF, and Scheduled-EF")
setup_tuning += (f". We therefore extended the grids upward for the {WORD[len(RC_M)]} configurations our conclusions rest on ({RC_NAMES}). A rate of 1.0 diverged for all of them "
                 f"on every dataset, but on the grayscale tasks 0.3 beat 0.1 for all {WORD[len(RC_M)]}, by {rng(gain03)} points of holdout accuracy. "
                 "Table~\\ref{tab:main} keeps the original grids; Section~\\ref{sec:rate} repeats the grayscale comparisons at 0.3.")

# seeds
five = [m for m in CONFIGS if all({55, 56} <= set(g(ds, m)['seeds']) | set(g(ds, m)['failed_seeds']) for ds in DSP if f'{ds}|{m}' in S)]
for m in CONFIGS:
    for ds in DSP:
        if f'{ds}|{m}' not in S:
            continue
        base = set(g(ds, m)['seeds']) | set(g(ds, m)['failed_seeds'])
        assert base == ({52, 53, 54, 55, 56} if m in five else {52, 53, 54}), (ds, m, base)
expect5 = ['fp16_64', 'int8up_64', 'fp16', 'less_frequent', 'quarter', 'matched_fp16', 'int8_2way', 'fedavg', 'fixed_matched', 'fixed10', 'gap_weighted']
order5 = [m for m in expect5 if m in five]
assert sorted(order5) == sorted(five), (five, order5)
assert {'fp16_64', 'fp16', 'less_frequent', 'matched_fp16', 'fixed_matched', 'fixed10', 'gap_weighted'} <= set(five), five
NAMES5 = {'fp16_64': '\\fq{}', 'int8up_64': '\\fq{}-8', 'fp16': None, 'less_frequent': None, 'quarter': None, 'matched_fp16': None, 'int8_2way': 'the stateful 8-bit scheme',
          'fedavg': 'FedAvg', 'fixed_matched': 'Matched-EF', 'fixed10': 'Fixed-10-EF', 'gap_weighted': '\\oursgw{}'}
seed_names = ['\\fq{} and its three ablations'] + [NAMES5[m] for m in order5 if NAMES5[m] and m != 'fp16_64']
setup_seeds = "Every configuration runs seeds 52--54, and those starred in Table~\\ref{tab:main} also run seeds 55--56."

# verification: torch builds, cross-machine repro, model replays
torch = sorted({r['torch'] for r in RUNS if r['dataset'] in DSP and r['stage'] in ('main', 'gray/main', 'scale_main', 'stress/main', 'mechanism')})
assert all(t.startswith('2.15.0') for t in torch), torch
rep = json.loads((REV / 'addendum_repro' / 'index.json').read_text())
rep_dir = next((REV / 'addendum_repro' / 'runs').glob('*'))
rman = json.loads((rep_dir / 'manifest.json').read_text())
orig = [r for r in RUNS if r['stage'] in ('main', 'gray/main') and r['dataset'] == rman['config']['dataset'] and r['seed'] == rman['seed']
        and r['method'] == 'fp16']
assert len(orig) == 1
o_rounds = json.loads((ROOT / orig[0]['dir'] / 'rounds.json').read_text())
n_rounds = json.loads((rep_dir / 'rounds.json').read_text())
assert len(o_rounds) == len(n_rounds)
assert all(a['upload_bytes'] == b['upload_bytes'] and a['download_bytes'] == b['download_bytes'] and
           [c['upload_bytes'] for c in a['clients']] == [c['upload_bytes'] for c in b['clients']] for a, b in zip(o_rounds, n_rounds))
dacc = max(abs(a['test_accuracy'] - b['test_accuracy']) * 100 for a, b in zip(o_rounds, n_rounds) if a['test_accuracy'] is not None)
FACTS['repro_max_acc_diff'] = dacc
FACTS['torch'] = torch


def ds_of_dir(p):
    m = re.search(r'_(mnist|fmnist|cifar100|cifar10)_', p)
    return m.group(1) if m else None


hist = json.loads((ROOT / 'strengthened_build' / 'model_verification.json').read_text())['models']
bench = ('strengthened_study/main/', 'strengthened_study/gray/main/', 'strengthened_study/stress/main/', 'strengthened_study/architecture/main/')
h_test = [m for m in hist if m['directory'].startswith(bench) and ds_of_dir(m['directory']) in DSP]
h_exact = sum(round(m['test_accuracy'] * m['official_test_examples']) == round(m['recorded_test_accuracy'] * m['official_test_examples']) for m in h_test)
later = json.loads((REV / 'verification' / 'models.json').read_text()) + json.loads((REV / 'verification' / 'models_addendum.json').read_text())
l_scope = [m for m in later if m['job'].get('dataset') in DSP]
l_exact = sum(m['exact'] for m in l_scope)
assert h_exact in (len(h_test), len(h_test) - 1) and l_exact == len(l_scope), (h_exact, len(h_test), l_exact, len(l_scope))
earlier_txt = (f"{h_exact} of {len(h_test)} earlier test counts (the exception is a one-prediction tie)" if h_exact < len(h_test)
               else f"all {len(h_test)} earlier test counts")
# every later run reported here must have been replayed
replayed = {m['identity'] for m in later}
unreplayed = []
for idx in ([REV / 'main' / 'index.json', REV / 'tune' / 'index.json', REV / 'scale_main' / 'index.json', REV / 'scale_tune' / 'index.json']
            + sorted(REV.glob('addendum_*/index.json')) + sorted(REV.glob('addendum8_*/index.json'))
            + sorted(REV.glob('addendumq_*/index.json')) + sorted(REV.glob('addendump_*/index.json'))):
    stage = idx.parent.name
    if idx.exists():
        for r in json.loads(idx.read_text()):
            if r.get('status') == 'completed' and r['job'].get('dataset', 'cifar100') in DSP and r['identity'] not in replayed:
                unreplayed.append((stage, r['job']))
FACTS.update(replay_earlier=[h_exact, len(h_test)], replay_later=l_exact, unreplayed=unreplayed)
if unreplayed:
    print('NOT YET REPLAYED:', len(unreplayed), unreplayed[:3])
    assert __import__('os').environ.get('PREVIEW_DATASETS') or __import__('os').environ.get('ALLOW_UNREPLAYED'), 'replay every reported run first'
v9 = json.loads((REV / 'verification' / 'runner_v9_check.json').read_text()) if HAVE8 else None
if HAVE8:
    assert v9['passed'] and len(v9['equivalence']) == 5 and all(x['identical'] for x in v9['equivalence'])
setup_verify = ("All runs use PyTorch 2.15.0 on CPUs and our own runner, in which \\fq{} is FedAvg with 16-bit wire precision, 64 local steps, and half the rounds"
                + (". The 8-bit runs use a copy that adds only the 8-bit codec and reproduced five recorded configurations exactly (packets, accuracies, and "
                   "final models). " if HAVE8 else '. ') +
                f"Traffic is the length of every encoded packet. On the second of our two machines, a recorded {NAME[rman['config']['dataset']]} run reproduced "
                f"every packet length, with per-round accuracy within {dacc:.2f} points, and FedAvg's tuning runs reproduced their grayscale holdout scores "
                + (f"within 0.01 points, while their {cifname(rc_cif)} scores moved by {nums([abs(x) for x in cal_cif])} points" if rc_cif else "within 0.01 points")
                + ". When we reloaded the saved models"
                + ('' if len(DSP) == 4 else f" of the runs on {DSN}") + f", {earlier_txt} and all {l_exact} later test or "
                "holdout counts matched exactly.")

if COMPACT:        # the same facts in fewer words (page limits)
    assert len(DSP) == 4 and HAVE8 and rc_cif and h_exact == len(h_test) - 1
    setup_verify = ("All runs use PyTorch 2.15.0 on CPUs and our own runner, in which \\fq{} is FedAvg with 16-bit wire precision, 64 local steps, and half the rounds; "
                    "the 8-bit runs use a copy that adds only the 8-bit codec and reproduced five recorded configurations exactly. Traffic is the length of every "
                    f"encoded packet. On our second machine, a recorded {NAME[rman['config']['dataset']]} run reproduced every packet length (accuracy within {dacc:.2f} "
                    f"points), and FedAvg's tuning runs moved by at most 0.01 points on the grayscale tasks but by {nums([abs(x) for x in cal_cif])} on {cifname(rc_cif)}. "
                    f"Reloading the saved models reproduced {h_exact} of {len(h_test)} earlier test counts (one tie) and all {l_exact} later test or holdout counts.")

# ------------------------------------------------------------------ tables
ROWS = [
    ('fp16_64', '\\textbf{\\fq{} (ours)}$^\\star$', 'Proposed'),
    ('int8up_64', '\\textbf{\\fq{}-8 (ours)}$^\\star$', None),
    ('fp16', 'FP16 only$^\\star$', 'Ablations'),
    ('less_frequent', 'Half rounds only$^\\star$', None),
    ('quarter', 'Quarter rounds only$^\\star$', None),
    ('matched_fp16', 'Matched-EF + FP16 down$^\\star$', None),
    ('int8_2way', '8-bit two-way, EF down$^\\star$', 'Stateful 8-bit (Section~\\ref{sec:int8})'),
    ('fedavg', 'FedAvg$^\\star$' if 'fedavg' in five else 'FedAvg', 'Dense baselines'),
    ('fedpaq', 'FedPAQ (8-bit up)' + ('$^\\star$' if 'fedpaq' in five else ''), None),
    ('fedprox', 'FedProx', None),
    ('scaffold', 'SCAFFOLD', None),
    ('prior', 'PRIOR (global)$^\\dagger$', None),
    ('dgc', 'DGC (per step)$^\\dagger$', None),
    ('fixed_topk', '\\topk{} 10\\%, no EF', 'Sparse baselines'),
    ('fixed10', 'Fixed-10-EF$^\\star$', None),
    ('scheduled_topk_ef', 'Scheduled-EF', None),
    ('fixed_matched', 'Matched-EF$^\\star$', None),
    ('gap_sample', '\\ours{}', None),
    ('gap_weighted', '\\oursgw{}$^\\star$', None),
    ('feddst', 'FedDST 50\\%$^\\dagger$', None),
    ('feddst80', 'FedDST 80\\%$^\\dagger$', None),
]
ROWS = [r for r in ROWS if r[0] in CONFIGS]
assert sorted(k for k, _, _ in ROWS) == CONFIGS
ROW_CITES = {'fedavg': 'mcmahan2017fedavg', 'fedprox': 'li2020fedprox', 'scaffold': 'karimireddy2020scaffold', 'prior': 'shi2023prior',
             'dgc': 'lin2018dgc', 'fixed_topk': 'stich2018sparsified', 'fixed10': 'stich2018sparsified,karimireddy2019ef',
             'feddst': 'bibikar2022feddst', 'feddst80': 'bibikar2022feddst', 'fedpaq': 'reisizadeh2020fedpaq'}


def cited(label, key):          # the citation goes before the seed/reference marker
    if key not in ROW_CITES:
        return label
    m = re.match(r'(.*?)(\$\^\\(?:star|dagger)\$)?$', label)
    return m.group(1) + '~\\cite{' + ROW_CITES[key] + '}' + (m.group(2) or '')


if EXT:
    ROWS = [(k, cited(label, k), grp) for k, label, grp in ROWS]


def fmt(s, bold=False):
    if s is None or s['mean'] is None:
        return '--'
    m = f"{s['mean']:.2f}"
    if bold:
        m = '\\textbf{' + m + '}'
    return m + (f"$\\pm${s['sd']:.2f}" if s['sd'] is not None else '')


WITH_FINAL = len(DSP) <= 2
cols = ['0.25', '0.5'] + (['final'] if WITH_FINAL else [])
best = {(ds, f): ranking(ds, f)[0] for ds in DSP for f in ('0.25', '0.5')}
ncol = 3 + len(cols) * len(DSP)
lines = []
for key, label, group in ROWS:
    if group:
        lines.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\textit{{{group}}}}}\\\\")
    here = [ds for ds in DSP if f'{ds}|{key}' in S]
    ratios = [g(ds, key)['ratio']['mean'] for ds in here]
    cells = [label, rng(ratios, 1 if key == 'dgc' else 2), rng([100 * g(ds, key)['down_share']['mean'] for ds in here], 0)]
    for ds in DSP:
        if ds not in here:
            cells += ['n/r'] * len(cols)
            continue
        e = g(ds, key)
        for f in cols:
            if e['failed_seeds']:
                cells.append(f"NF ({len(e['failed_seeds'])}/{len(e['seeds']) + len(e['failed_seeds'])})")
            elif f == 'final':
                cells.append(fmt(e['final']))
            else:
                cells.append(fmt(e['budget'][f], bold=best[(ds, f)] == key))
    lines.append(' & '.join(cells) + '\\\\')
any_nf = any(g(ds, k)['failed_seeds'] for ds in DSP for k in CONFIGS if f'{ds}|{k}' in S)
any_dash = any(g(ds, k)['budget'][f]['mean'] is None for ds in DSP for k in CONFIGS for f in ('0.25', '0.5') if f'{ds}|{k}' in S)
any_nr = any(f'{ds}|{k}' not in S for ds in DSP for k in CONFIGS)
head = ' & & & ' + ' & '.join(f"\\multicolumn{{{len(cols)}}}{{c}}{{{NAME[ds]}}}" for ds in DSP) + '\\\\\n'
head += ''.join(f"\\cmidrule(lr){{{4 + i * len(cols)}-{3 + (i + 1) * len(cols)}}}" for i in range(len(DSP))) + '\n'
head += 'Method & Traffic & Down & ' + ' & '.join(('25\\% & 50\\%' + (' & Final' if WITH_FINAL else '')) for _ in DSP) + '\\\\'
cap = ("Two-way traffic relative to FedAvg (Traffic), its download share (Down, \\%), and test accuracy (\\%, mean $\\pm$ SD) at 25\\% and "
       "50\\% of FedAvg's traffic" + (" and at the end of training (Final)" if WITH_FINAL else '') + "; best per budget column in bold. "
       "$^\\star$Seeds 52--56, others 52--54. " + ("NF: numerical failure ($k$ of $n$ seeds); " if any_nf else '') +
       ("--: no evaluation within the budget; " if any_dash else '') + ("n/r: not run; " if any_nr else '') + "$^\\dagger$reference configuration (Section~\\ref{sec:discussion}). "
       "The last rounds of \\fq{}, FP16 only" + (", and the 8-bit two-way scheme" if edge8 is not None else '') + f" overshoot a budget by at most "
       f"{max(edge_max, edge8 or 0):.{2 if edge8 else 3}f}\\% of FedAvg's traffic, as headers" + (" and block scales" if edge8 is not None else '')
       + " do not shrink, and are scored at their next-to-last rounds.")
if COMPACT:
    cap = ("Two-way traffic relative to FedAvg (Traffic), download share (Down, \\%), and test accuracy (\\%, mean $\\pm$ SD) at 25\\% and 50\\% of FedAvg's "
           "traffic; best per column in bold. $^\\star$Seeds 52--56, others 52--54. " + ("NF: numerical failure ($k$ of $n$ seeds); " if any_nf else '')
           + ("--: no evaluation within the budget; " if any_dash else '') + "$^\\dagger$reference configuration (Section~\\ref{sec:discussion}). "
           f"Headers and block scales push the last rounds of \\fq{{}}, FP16 only, and the 8-bit two-way scheme past a budget, by at most "
           f"{max(edge_max, edge8 or 0):.2f}\\% of FedAvg's traffic, so they are scored one round earlier.")
    assert not any_nr and edge8 is not None
if EXT and not COMPACT:
    cap += " Rows without a citation are specified in Section~\\ref{sec:method} and Appendix~\\ref{app:configs}."
table_main = ("\\begin{table*}[t]\n\\centering\n\\caption{" + cap + "}\n\\label{tab:main}\n\\scriptsize\n\\setlength{\\tabcolsep}{" +
              ('3.2pt' if WITH_FINAL else '3.4pt') + "}\n\\begin{tabular}{l" + 'c' * (ncol - 1) + "}\n\\toprule\n" + head + "\n\\midrule\n" +
              '\n'.join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}")

if WITH_FINAL or DROP_ABL:
    table_abl = ''
else:
    abl = []
    for key, label in [('fedavg', 'FedAvg'), ('fp16', 'FP16 only'), ('less_frequent', 'Half rounds only'), ('fp16_64', '\\textbf{\\fq{}}'),
                       ('int8up_64', '\\textbf{\\fq{}-8}'), ('int8_2way', '8-bit two-way'),
                       ('matched_fp16', 'Matched-EF + FP16 down'), ('fixed_matched', 'Matched-EF')]:
        if key not in CONFIGS:
            continue
        here = [ds for ds in DSP if f'{ds}|{key}' in S]
        cells = [label, rng([g(ds, key)['ratio']['mean'] for ds in here], 2)]
        for ds in DSP:
            if ds not in here:
                cells.append('n/r')
                continue
            e = g(ds, key)
            cells.append('NF' if e['failed_seeds'] else fmt(e['final']))
        abl.append(' & '.join(cells) + '\\\\')
    table_abl = ("\\begin{table}[t]\n\\centering\n\\caption{Final test accuracy (\\%, mean $\\pm$ SD over seeds 52--56" + ('' if 'fedavg' in five else '; FedAvg 52--54') + ") when each schedule ends, "
                 "and traffic relative to FedAvg.}\n\\label{tab:ablation}\n\\scriptsize\n\\setlength{\\tabcolsep}{1.5pt}\n"
                 "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{1.95cm}c" + 'c' * len(DSP) + "@{}}\n\\toprule\nMethod & Traffic & " +
                 ' & '.join(SHORT[d] for d in DSP) + "\\\\\n\\midrule\n" + '\n'.join(abl) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}")

scale_rows = []
if SC:
    present = [m for m in ['fedavg', 'fp16', 'less_frequent', 'quarter', 'fp16_64', 'int8up_64', 'fixed10', 'gap_weighted'] if m in SC]
    bst = {k: max(present, key=lambda m: SC[m][k]['mean']) for k in ('b25', 'b50')}
    for key, label in [('fedavg', 'FedAvg'), ('fp16', 'FP16 only'), ('less_frequent', 'Half rounds only'), ('quarter', 'Quarter rounds only'),
                       ('fp16_64', '\\textbf{\\fq{} (ours)}'), ('int8up_64', '\\textbf{\\fq{}-8 (ours)}'), ('fixed10', 'Fixed-10-EF'), ('gap_weighted', '\\oursgw{}')]:
        e = SC.get(key)
        if e:
            scale_rows.append(f"{label} & {e['ratio']['mean']:.2f} & {fmt(e['b25'], bst['b25'] == key)} & {fmt(e['b50'], bst['b50'] == key)} & {fmt(e['final'])}\\\\")
scale_edge = ''
if have_scale:
    for m, f in [('fp16_64', 0.25), ('fp16', 0.5)]:
        rr = [r for r in scale_runs if r['method'] == m]
        used = [max(rnd for rnd, b, _ in r['curve'] if b <= f * r['dense_horizon']) for r in rr]
        FACTS.setdefault('scale_budget_rounds', {})[m] = used
    scale_edge = (f" As in Table~\\ref{{tab:main}}, \\fq{{}} and FP16 only are scored at rounds {FACTS['scale_budget_rounds']['fp16_64'][0]} and "
                  f"{FACTS['scale_budget_rounds']['fp16'][0]}" + ("." if COMPACT else ", their last evaluations within the 25\\% and 50\\% budgets."))
    assert len(set(FACTS['scale_budget_rounds']['fp16_64'])) == 1 and len(set(FACTS['scale_budget_rounds']['fp16'])) == 1
scale_caption = ("Scale check (CIFAR-100, 100 clients, 10\\% participation, seeds 92--94, evaluation every five rounds): "
                 "accuracy (\\%, mean $\\pm$ SD) at the 25\\% and 50\\% budgets and at the end; best budget value in bold." + scale_edge)

# ------------------------------------------------------------------ captions, discussion, limits, abstract, conclusion
SHOWN = DSP if len(DSP) < 4 else [d for d in DSP if d != 'mnist']
fig_cap = ("Test accuracy versus cumulative two-way traffic (mean over seeds, setup included)" +
           (f" on {andlist(NAME[d] for d in SHOWN)}" + (" (MNIST crowds near 95\\%; see Table~\\ref{tab:main})" if len(SHOWN) < len(DSP) else '') +
            f" and, in ({'abcd'[len(SHOWN)]}), the scale check" if have_scale else f" on {DSN}") +
           ". Dashed lines mark the 25\\% and 50\\% budgets; each curve ends with its schedule." +
           (" FedDST-80 stays at 1\\% on CIFAR-100, below the axis." if 'cifar100' in dst_chance and not HAVEQ else ''))   # Fig. 2 shows FedDST-80 only before quarter rounds
scale_best25 = have_scale and FACTS['scale_order25'][0] == 'fp16_64'
fp16_better50_scale = have_scale and SCC['fp16_64-fp16|b50']['mean'] < 0
scale_loss = have_scale and FACTS['scale_fq_minus_fedavg_final'] < 0
b50_gap = d50b
scale50 = (shown(SC['fp16']['b50']['mean']) - shown(SC['fp16_64']['b50']['mean'])) if have_scale else None
stateful = (" With full participation and client-side state, the stateful 8-bit scheme was slightly more accurate at the same quarter" + ('' if DS8 == DSP else f" on {DSN8}") + "." if HAVE8 else '')
rule_core = (" These results suggest a simple rule: lower the precision first" + (", to 16 bits on a stateless downlink and to 8 bits on the uplink or where clients keep "
        "state," if HAVE8 else " to 16 bits,") + " and halve the rounds only when the budget is a quarter of FedAvg's traffic or less"
        + ((": halving them a second time cost more accuracy than halving the precision, and in the partial-participation scale check even one halving "
            "cost final accuracy.") if scale_loss and HAVEQ and Q_BEHIND else
           ", because halving the rounds cost final accuracy in the partial-participation scale check." if scale_loss else '.'))
rule = stateful + rule_core
sens_ok = have_sens and FACTS['rate03_first_old'] == SENS_DS and not FACTS['rate03_reordered']
head = ("In our runs \\fq{} was more accurate at a quarter of FedAvg's traffic than every baseline and ablation on " + EACH + (" and in the scale check" if scale_best25 else '')
        + (", and \\fq{}-8 matched it with three quarters of the traffic" + ('' if DS8 == DSP else f" on {DSN8}") if HAVE8 and fq8_level else ''))
if len(fp_wins) == len(DSP):
    head2 = (("In our experiments, \\fq{} led every baseline and every other ablation at a quarter of FedAvg's traffic on " + EACH) if Q_TOP else
             ("In our experiments, \\fq{} led every baseline and ablation at a quarter of FedAvg's traffic" + (" on " + EACH + " and in the scale check" if scale_best25 else ''))
             + (", and \\fq{}-8 matched it with three quarters of that traffic" + ('' if DS8 == DSP else f" on {DSN8}") if HAVE8 and fq8_level else '') + ". "
             + (("Quarter rounds alone " + ("matched" if all(c['ci'][0] <= 0 <= c['ci'][1] for c in qc) else "beat") + f" \\fq{{}} on {andlist(NAME[d] for d in Q_TOP)} "
                 + f"but trailed it on the other {WORD[len(FQ_TOP)]} datasets" + (" and in the scale check" if scale_best25 else '') + ". ") if Q_TOP else ''))
    disc_when = (head2 + "FP16 alone did better than \\fq{} at half of FedAvg's traffic, by " + rng(b50_gap) + " points on the benchmark"
                 + ((f" (clearly only on {andlist(excl50)})" if len(excl50) < len(DSP) else '') if excl50 else ' (no interval excludes zero)')
                 + (f" and {scale50:.2f} in the scale check" if fp16_better50_scale else '')
                 + (f", and the stateful 8-bit scheme did better at a quarter, by {rng(two_fq)} points, where clients can keep state" + ('' if DS8 == DSP else f" on {DSN8}")
                    if HAVE8 else '') + "." + rule_core)
    if COMPACT and not Q_TOP and scale_best25 and fq8_level and fp16_better50_scale:   # the same facts, once (Section VI has the numbers)
        disc_when = ("At a quarter of FedAvg's traffic, \\fq{} led every baseline and ablation, \\fq{}-8 matched it with three quarters of that traffic, "
                     "and only the stateful 8-bit scheme, which needs client state, did better; at half the traffic, FP16 alone did better." + rule_core)
else:
    fq_w = [d for d in DSP if d not in fp_wins]
    disc_when = (head + ". At half of FedAvg's traffic, FP16 alone, which can then run almost its whole schedule, was more accurate on "
                 + andlist(NAME[d] for d in fp_wins) + f" (by {nums([x for d, x in zip(DSP, b50_gap) if d in fp_wins])} points)"
                 + (f" and in the scale check (by {scale50:.2f})" if fp16_better50_scale else '')
                 + ", but \\fq{} stayed ahead on " + andlist(NAME[d] for d in fq_w)
                 + f" (by {nums([-x for d, x in zip(DSP, b50_gap) if d in fq_w])} points)." + rule)
sizes = [(24 + 4 * dims[d]) / 1e6 for d in DSP]
limits = (f"Apart from the scale check, the models are small ({rng(sizes, 2)}\\,MB per dense transfer)"
          + (f", the benchmark covers {WORD[len(DSP)]} datasets," if len(DSP) < 4 else '') +
          " and trained for short fixed horizons, and FP16 resolves update coordinates below $2^{-14}$ only to $2^{-24}$."
          + (f" Halving the rounds cost {-FACTS['scale_fq_minus_fedavg_final']:.2f} points of final accuracy with 10\\% participation "
             "and may cost more when clients take part less often" if scale_loss else '')
          + ("; the stateful 8-bit scheme ran with full participation only, so its partial-participation cost is computed." if HAVE8 else '.'))
INC = "FedPAQ, error-feedback \\topk{}, and DGC" if HAVEP else "error-feedback \\topk{}, DGC, FedDST, and SCAFFOLD"
if Q_TOP:          # quarter rounds alone matches or beats FedQuarter at 25% on some datasets
    n_all = len(OLD) - 1
    q_word = 'matches' if all(c['ci'][0] <= 0 <= c['ci'][1] for c in qc) else 'beats'
    q_scale = have_scale and SCQ and min(SCC['fp16_64-quarter|b25']['diffs']) > 0
    abs_rank = (f"\\fq{{}} is more accurate than {n_all - 1} of the {n_all} baselines and ablations on {EACH}, including {INC}, and leads the best baseline "
                f"by {rng(leadb)} points. The remaining one, FedAvg with four times fewer, four times longer rounds, {q_word} it on {andlist(NAME[d] for d in Q_TOP)} "
                f"but trails it on the other {WORD[len(FQ_TOP)]} datasets" + (" and with partial participation" if q_scale else '') + ". "
                f"The final accuracy of \\fq{{}} is {final_phrase}. ")
else:
    abs_rank = (f"\\fq{{}} is more accurate than all {len(OLD) - 1} baselines and ablations, including "
                + ("FedPAQ, error-feedback \\topk{}, DGC, and FedAvg with four times fewer, four times longer rounds" if HAVEQ and HAVEP else INC)
                + f". It leads the closest ablation by {rng(lead2)} points and the best baseline by {rng(leadb)} points, and its final accuracy is {final_phrase}. ")
abs_results = (f"We test it on {DSN} with holdout-tuned learning rates, counting every application byte. At 25\\% of FedAvg's traffic, "
               + abs_rank +
               f"To reach preset accuracy targets, it needs {rng1(fac_fa)} times less traffic than FedAvg. "
               + ((("" if DS8 == DSP else f"On {DSN8}, ")
                   + ("\\fq{}-8, which uploads 8-bit updates, matches it with 3/16 of the traffic" if fq8_level else
                      "\\fq{}-8, which uploads 8-bit updates, sends 3/16 of FedAvg's traffic")
                   + f"; a stateful 8-bit scheme is {rng(two_fq)} points more accurate but needs every client to track the server's model. ") if HAVE8 else '')
               + ("The grayscale rankings hold, up to near-ties, at a better-tuned rate. " if sens_ok else '')
               + (("With 100 clients and 10\\% participation, \\fq{} again beats every baseline at that budget"
                   + (f" but ends {-FACTS['scale_fq_minus_fedavg_final']:.2f} points below FedAvg's final accuracy." if scale_loss else '.'))
                  if scale_best25 else ''))
intro_cmp = (f"a comparison against {NCONF - 1} other configurations" + ((", including FedPAQ and a stateful 8-bit scheme," if HAVEP else ", including a stateful 8-bit scheme,") if HAVE8 else '') +
             f" on {WORD[len(DSP)]} datasets at equal two-way budgets and at fixed accuracy targets, with holdout-tuned learning rates and five seeds for the main groups")
if COMPACT:
    intro_cmp = f"a comparison against {NCONF - 1} other configurations, including FedPAQ, at equal two-way budgets and fixed accuracy targets on {WORD[len(DSP)]} datasets"
conclusion = ("\\fq{} halves both the bytes per value and the number of exchanges, sending a quarter of FedAvg's two-way traffic with the same local "
              "computation and no client state" + ("; \\fq{}-8 sends 3/16" if HAVE8 else '') + ". "
              + (f"At a quarter of the traffic, \\fq{{}} was more accurate than {len(OLD) - 2} of the {len(OLD) - 1} baselines and ablations on {EACH}"
                 + "; the remaining one, FedAvg with four times fewer, four times longer rounds, "
                 + ("matched" if all(c['ci'][0] <= 0 <= c['ci'][1] for c in qc) else "beat") + f" it on {andlist(NAME[d] for d in Q_TOP)}"
                 + (" but fell behind in a 100-client test" if scale_best25 else '')
                 if Q_TOP else
                 f"At a quarter of the traffic, \\fq{{}} was more accurate than all {len(OLD) - 1} baselines and ablations on {EACH}" + (" and in a 100-client test" if scale_best25 else ''))
              + (f". Its final accuracy was within {within:.2f} points of FedAvg's on the benchmark" if not above else f". Its final accuracy was {final_phrase} on the benchmark")
              + (f", but {-FACTS['scale_fq_minus_fedavg_final']:.2f} points lower with 10\\% participation" if scale_loss else '') + ". "
              + f"It reached the preset accuracy targets with {rng1(fac_fa)} times less traffic than FedAvg. "
              + ("Halving the rounds a second time instead of the precision cost accuracy, and uplink sparsification stayed above half of FedAvg's traffic. "
                 if HAVEQ and Q_BEHIND else "Uplink sparsification, in contrast, stayed above half of FedAvg's traffic. ")
              + "For bandwidth-limited FL, we recommend lowering the precision of both directions and synchronizing less often before adapting what the uplink sends.")
uplink_ratios = [g(ds, m)['ratio']['mean'] for ds in DSP for m in ('fixed_topk', 'fixed10', 'scheduled_topk_ef', 'fixed_matched', 'gap_sample', 'gap_weighted')]
assert min(uplink_ratios) > 0.5
FACTS['uplink_only_min_ratio'] = min(uplink_ratios)

limit_rates = (("Table~\\ref{tab:main} keeps the original grids, which stop below the best grayscale rate. Only "
                f"{WORD[len(SENS_M)]} configurations were rerun at 0.3" + (", and the scale check was not rerun at its better rate."
                                                                         if FACTS.get('scale_rate_below_best') else '.'))
               if have_sens else "Most selected learning rates sit at the top of their grids.")
# ------------------------------------------------------------------ fill and compile
fill = {'ABS_RESULTS': abs_results, 'INTRO_COMPARISON': intro_cmp, 'SETUP_DATA': setup_data, 'SETUP_MATCHED': setup_matched,
        'SETUP_TUNING': setup_tuning, 'SETUP_SEEDS': setup_seeds, 'SETUP_VERIFY': setup_verify, 'TABLE_MAIN': table_main, 'RES_INT8': res_int8,
        'FIG_CAPTION': fig_cap, 'RES_MAIN': res_main, 'RES_ABL': res_abl, 'TABLE_ABL': table_abl, 'RES_SCALE': res_scale,
        'SCALE_CAPTION': scale_caption, 'SCALEROWS': '\n'.join(scale_rows), 'RES_ADAPT': res_adapt, 'RES_STAB': res_stab,
        'DISC_WHEN': disc_when, 'LIMITS': limits, 'CONCLUSION': conclusion, 'RES_RATE': res_rate, 'TABLE_RATE': table_rate, 'LIMIT_RATES': limit_rates, 'RES_TARGET': res_target, 'TABLE_TARGET': table_target}
tex = (D / 'main_template.tex').read_text()
OUT_DIR = D
if EXT:
    import shutil
    # every setting the appendix states, checked against the manifests of the Table I runs
    cfg = {}
    for r_ in RUNS:
        if r_['stage'] in ('main', 'gray/main') and r_['dataset'] in DSP and r_['method'] in CONFIGS:
            c_ = json.loads((ROOT / r_['dir'] / 'manifest.json').read_text())['config']
            if c_['num_clients'] == 10 and c_['participation'] == 1.0:
                cfg.setdefault(r_['method'], []).append(c_)

    def one(m, key):
        vals = {json.dumps(c_.get(key)) for c_ in cfg[m]}
        assert len(vals) == 1, (m, key, vals)
        return json.loads(vals.pop())

    for m, cs in cfg.items():
        assert all(c_['batch_size'] == 128 and c_['lr_schedule'] == 'cosine' and c_['tensor_batches'] and c_['local_epochs'] == 1
                   and c_.get('schedule_horizon', 0) == 0 for c_ in cs), m
        k_ = 128 if m == 'quarter' else 64 if m in ('fp16_64', 'int8up_64', 'less_frequent', 'fedpaq') else 32
        assert all(c_['local_steps'] == k_ for c_ in cs), m
        assert all(c_['comm_rounds'] == {'mnist': 50, 'fmnist': 50}.get(c_['dataset'], 100) * (32 if m == 'dgc' else 1) // (k_ // 32) for c_ in cs), m
    for m in ('fixed10', 'scheduled_topk_ef', 'fixed_matched', 'matched_fp16', 'gap_sample', 'gap_weighted', 'fedprox'):
        assert one(m, 'proximal_coef') == 0.01 and one(m, 'method') in ('fixed_topk_ef', 'scheduled_topk_ef', 'proposed', 'fedprox'), m
    assert one('fixed_topk', 'method') == 'fixed_topk' and one('fixed_topk', 'k0') == 0.1 and not one('fixed_topk', 'no_error_feedback')
    assert one('fixed10', 'k0') == 0.1 and one('scheduled_topk_ef', 'k0') == 0.1
    for m in ('gap_sample', 'gap_weighted'):
        assert one(m, 'k0') == 0.1 and one(m, 'kmin') == 0.01 and not one(m, 'no_error_feedback')
        assert {c_.get('calibration') for c_ in cfg[m]} <= {None, 'all'}        # v6 runs always probed every client
    assert one('gap_sample', 'aggregation') == 'sample' and one('gap_weighted', 'aggregation') == 'auto'
    assert {c_.get('temperature') for c_ in cfg['gap_weighted']} <= {None, 1.0}       # v6 runs: weights exp(-gap), i.e. tau = 1
    assert one('fp16', 'wire_precision') == 'float16' and one('less_frequent', 'wire_precision') == 'float32'
    assert one('matched_fp16', 'wire_precision') == 'float16' and one('fixed_matched', 'wire_precision') == 'float32'
    assert one('int8_2way', 'wire_precision') == 'int8' and one('int8_2way', 'int8_bucket') == 512 and not one('int8_2way', 'uplink_int8')
    assert one('int8up_64', 'wire_precision') == 'float16' and one('int8up_64', 'uplink_int8') and one('int8up_64', 'int8_bucket') == 512
    if HAVEP:
        assert one('fedpaq', 'wire_precision') == 'float32' and one('fedpaq', 'uplink_int8') and one('fedpaq', 'int8_bucket') == 512
        assert one('fedpaq', 'method') == 'fedavg' and one('fedpaq', 'aggregation') == 'auto'
    if HAVEQ:
        assert one('quarter', 'wire_precision') == 'float32' and not one('quarter', 'uplink_int8') and one('quarter', 'method') == 'fedavg'
    assert (one('dgc', 'dgc_momentum'), one('dgc', 'dgc_clip_norm'), one('dgc', 'dgc_warmup_rounds'), one('dgc', 'dgc_warmup_retention'),
            one('dgc', 'dgc_warmup_lr_factor'), one('dgc', 'k0')) == (0.9, 1.0, 128, 0.25, 0.1, 0.1)
    assert (one('prior', 'prior_local_steps'), one('prior', 'prior_prox_steps'), one('prior', 'prior_lambda'), one('prior', 'prior_personal_lr'),
            one('prior', 'prior_eta'), one('prior', 'prior_beta')) == (8, 4, 15.0, 0.01, 0.05, 1.0)
    assert (one('feddst', 'sparsity'), one('feddst', 'dst_adjust_interval'), bool(one('feddst', 'cached_masks'))) == (0.5, 1, False)
    assert (one('feddst80', 'sparsity'), one('feddst80', 'dst_adjust_interval'), one('feddst80', 'cached_masks')) == (0.8, 10, True)
    for m in ('feddst', 'feddst80'):
        assert (one(m, 'dst_prune_fraction'), one(m, 'dst_stop_fraction'), one(m, 'dst_adjust_epoch')) == (0.3, 0.75, 1)
    assert one('scaffold', 'aggregation') == 'auto' and one('dgc', 'aggregation') == 'auto'
    matched = sorted({c_['dataset']: c_['k0'] for c_ in cfg['fixed_matched']}.values())
    assert matched == sorted({c_['dataset']: c_['k0'] for c_ in cfg['matched_fp16']}.values()) and len(matched) == len(DSP)
    apx_matched = f"{100 * matched[0]:.1f}--{100 * matched[-1]:.1f}\\% by dataset"
    assert apx_matched in setup_matched, (apx_matched, setup_matched)
    FACTS['appendix_settings_checked'] = sorted(cfg)
    appendix = (D / 'appendix_template.tex').read_text().replace('%%APX_MATCHED%%', apx_matched)
    for old, new in [
            ("The dense baselines are FedAvg, FedProx, SCAFFOLD, PRIOR's global model, DGC,",
             "The dense baselines are FedAvg~\\cite{mcmahan2017fedavg}, FedProx~\\cite{li2020fedprox}, SCAFFOLD~\\cite{karimireddy2020scaffold}, "
             "PRIOR's global model~\\cite{shi2023prior}, DGC~\\cite{lin2018dgc},"),
            ("and FedPAQ, which we run with", "and FedPAQ~\\cite{reisizadeh2020fedpaq}, which we run with"),
            ("The sparse ones are plain \\topk{} (10\\%, no EF), Fixed-10-EF,", "The sparse ones are plain \\topk{}~\\cite{stich2018sparsified} (10\\%, no EF), Fixed-10-EF~\\cite{stich2018sparsified,karimireddy2019ef},"),
            ("We also run FedDST at 50\\% sparsity", "We also run FedDST~\\cite{bibikar2022feddst} at 50\\% sparsity"),
            ("which replaces \\fq{}'s round halving with a sparse uplink.",
             "which replaces \\fq{}'s round halving with a sparse uplink (all specified in Appendix~\\ref{app:configs})."),
            ("\\item \\fq{} and a byte-level model of two-way traffic that explains why it beats uplink-only compression (Section~\\ref{sec:method});",
             "\\item \\fq{}, a byte-level model of two-way traffic that explains why it beats uplink-only compression (Section~\\ref{sec:method}), and a convergence bound (Appendix~\\ref{app:conv});"),
            ("cannot compete (Sections~\\ref{sec:analysis} and~\\ref{sec:adaptive}).",
             "cannot compete (Sections~\\ref{sec:analysis} and~\\ref{sec:adaptive}; proof in Appendix~\\ref{app:prop})."),
            ("\\textit{Proof sketch.} At $y=0$ the Jacobian $I-A+(\\tau/r)AC$ is similar to $I-A^{1/2}[I-(\\tau/r)C]A^{1/2}$, whose eigenvalues lie in $[0,1)$ exactly when $\\tau\\lambda_{\\max}(C)/r<1$.",
             "\\textit{Proof.} See Appendix~\\ref{app:prop}."),
            ("\\section*{Acknowledgment}", appendix + "\n\\section*{Acknowledgment}")]:
        assert tex.count(old) == 1, old[:60]
        tex = tex.replace(old, new)
    OUT_DIR = D / 'extended'
    OUT_DIR.mkdir(exist_ok=True)
    for name in ('refs.bib', 'fig_traffic.pdf'):
        shutil.copy(D / name, OUT_DIR / name)
for k, v in fill.items():
    tag = f'%%{k}%%'
    assert tex.count(tag) == 1, tag
    tex = tex.replace(tag, v)
assert '%%' not in tex, re.findall(r'%%\w+%%', tex)
(OUT_DIR / 'main.tex').write_text(tex)
(OUT_DIR / ('facts_extended.json' if EXT else 'facts_v4.json')).write_text(json.dumps(FACTS, indent=1, default=str))
subprocess.run(['latexmk', '-pdf', '-interaction=nonstopmode', '-silent', 'main.tex'], cwd=OUT_DIR, capture_output=True, text=True)
log = (OUT_DIR / 'main.log').read_text(errors='ignore')
pages = subprocess.run(['pdfinfo', str(OUT_DIR / 'main.pdf')], capture_output=True, text=True).stdout
print([l for l in pages.splitlines() if l.startswith('Pages')], 'overfull:', log.count('Overfull'), 'undefined:', log.count('undefined'),
      'PH left:', tex.count('\\PH') - 1, 'errors:', log.count('! '))
for k in ('RES_MAIN', 'RES_ABL', 'RES_SCALE', 'RES_ADAPT', 'RES_STAB', 'ABS_RESULTS', 'SETUP_VERIFY', 'SETUP_TUNING', 'SETUP_DATA', 'SETUP_MATCHED'):
    print(f'--- {k}\n{fill[k]}')
