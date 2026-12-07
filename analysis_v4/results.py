"""Compute every number used in the paper from raw run files (runs.json from collect_runs.py)
plus the stage outcome indexes (for numerical failures). No imputation.

Usage: python -I results.py SET_2026_ROOT runs.json OUT.json
"""
import glob
import itertools
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT, RUNS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = json.loads(RUNS.read_text())
DS = ['mnist', 'fmnist', 'cifar10', 'cifar100']
BUDGETS = [0.25, 0.5, 0.75, 1.0]
MiB = 2 ** 20
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {'n': 0, 'mean': None, 'sd': None}
    return {'n': len(xs), 'mean': st.mean(xs), 'sd': st.stdev(xs) if len(xs) > 1 else None}


def norm_job(job):
    """Map an index job to the method key used by collect_runs."""
    v = job.get('variant') or job.get('method')
    alias = {'proposed': 'gap_weighted', 'fixed_topk_ef': 'fixed10'}
    if 'combo' in job:
        return job['combo']
    return alias.get(v, v)


# ---- numerical failures recorded in outcome indexes ----
failures = []
for path in glob.glob(str(ROOT / 'strengthened_study/**/index.json'), recursive=True) + \
        glob.glob(str(ROOT / 'major_revision/*/index.json')):
    stage = str(Path(path).parent.relative_to(ROOT))
    for r in json.loads(Path(path).read_text()):
        status = r.get('status')
        if status in ('numerical_failure', 'failed', 'execution_error') or (status is None and r.get('error')):
            failures.append({'stage': stage, 'job': r.get('job', {k: r.get(k) for k in ('dataset', 'method', 'seed')}),
                             'status': status, 'error': r.get('error')})

# ---- reference (FedAvg) traffic per dataset ----
main = [r for r in rows if r['stage'] in ('main', 'gray/main')]
ref = {}
for ds in DS:
    fed = [r for r in main if r['dataset'] == ds and r['method'] == 'fedavg']
    ref[ds] = fed[0]['dense_horizon']
    assert all(r['total'] == ref[ds] for r in fed)


def score(r, f):
    under = [a for (_, b, a) in r['curve'] if b <= f * ref[r['dataset']]]
    return under[-1] if under else None


TARGETS = json.loads((ROOT / 'major_revision' / 'protocol.json').read_text())['targets']   # accuracy targets of the protocol (%)


def to_target(r, t):
    """Cumulative two-way bytes (setup included) at the first evaluation with test accuracy >= t; None if never reached."""
    hit = [b for (_, b, a) in r['curve'] if a >= t]
    return hit[0] if hit else None


groups = defaultdict(list)
for r in main:
    groups[(r['dataset'], r['method'])].append(r)

main_failed = defaultdict(list)
for x in failures:
    j = x['job']
    if x['stage'] in ('major_revision/main', 'strengthened_study/main', 'strengthened_study/gray/main') or x['stage'].startswith(
            ('major_revision/addendum_main', 'major_revision/addendum8_main', 'major_revision/addendumq_main', 'major_revision/addendump_main')):
        main_failed[(j.get('dataset'), norm_job(j))].append(j.get('seed'))

summary = {}
for (ds, m), rr in sorted(groups.items()):
    rr = sorted(rr, key=lambda r: r['seed'])
    failed = sorted(main_failed.get((ds, m), []))
    entry = {
        'seeds': [r['seed'] for r in rr], 'failed_seeds': failed, 'lr': sorted({r['lr'] for r in rr}),
        'cohorts': sorted({r['cohort'] for r in rr}), 'torch': sorted({r['torch'] for r in rr}),
        'final': stats([r['final'] for r in rr]),
        'mib': stats([r['total'] / MiB for r in rr]),
        'ratio': stats([r['total'] / ref[ds] for r in rr]),
        'down_share': stats([r['down'] / r['total'] for r in rr]),
        'up_share': stats([(r['up'] - (r['setup'] if False else 0)) / r['total'] for r in rr]),
        'setup_share': stats([r['setup'] / r['total'] for r in rr]),
        'retention': stats([st.mean(r['coords']) for r in rr]),
        'budget': {str(f): stats([score(r, f) for r in rr]) for f in BUDGETS},
        'budget_by_seed': {str(f): {r['seed']: score(r, f) for r in rr} for f in BUDGETS},
        'final_by_seed': {r['seed']: r['final'] for r in rr},
        'rounds': sorted({r['rounds'] for r in rr}),
        'to_target_mib': {str(t): (stats([to_target(r, t) / MiB for r in rr]) if not failed and all(to_target(r, t) is not None for r in rr) else None)
                          for t in TARGETS.get(ds, [])},
        'to_target_by_seed': {str(t): {r['seed']: to_target(r, t) for r in rr} for t in TARGETS.get(ds, [])},
    }
    summary[f'{ds}|{m}'] = entry


def paired(a, b):
    seeds = sorted(set(a) & set(b))
    d = [a[s] - b[s] for s in seeds if a[s] is not None and b[s] is not None]
    out = {'n': len(d), 'seeds': seeds, 'diffs': d}
    if len(d) > 1:
        m, s = st.mean(d), st.stdev(d)
        e = T95[len(d) - 1] * s / math.sqrt(len(d))
        null = [abs(st.mean([x * g for x, g in zip(d, signs)])) for signs in itertools.product([-1, 1], repeat=len(d))]
        out.update(mean=m, sd=s, ci=[m - e, m + e], signflip_p=sum(v >= abs(m) - 1e-12 for v in null) / len(null))
    return out


contrasts = {}
for ds in DS:
    for a_m, b_m in [('gap_weighted', 'fixed_matched'), ('gap_weighted', 'fp16'), ('gap_weighted', 'less_frequent'),
                     ('gap_weighted', 'fixed10'), ('fixed_matched', 'fixed10'), ('fp16', 'less_frequent'),
                     ('fp16_64', 'fp16'), ('fp16_64', 'less_frequent'), ('matched_fp16', 'fixed_matched'), ('matched_fp16', 'fp16'),
                     ('fp16_64', 'matched_fp16'), ('fp16_64', 'fixed_matched'), ('fp16_64', 'gap_weighted'), ('fp16_64', 'fixed10'),
                     ('fp16_64', 'fedavg'), ('fp16', 'fedavg'), ('less_frequent', 'fedavg'), ('matched_fp16', 'fedavg'),
                     ('gap_weighted', 'gap_sample'), ('fp16_64', 'feddst80'), ('fp16_64', 'scheduled_topk_ef'),
                     ('fp16_64', 'int8_2way'), ('fp16_64', 'int8up_64'), ('int8_2way', 'fp16'), ('int8_2way', 'fedavg'),
                     ('int8up_64', 'fedavg'), ('int8up_64', 'less_frequent'), ('int8_2way', 'int8up_64'),
                     ('fp16_64', 'quarter'), ('quarter', 'fedavg'), ('quarter', 'less_frequent'), ('quarter', 'fp16'), ('int8up_64', 'quarter'),
                     ('int8_2way', 'quarter'), ('fp16_64', 'fedpaq'), ('int8up_64', 'fedpaq'), ('fedpaq', 'fedavg'), ('fedpaq', 'less_frequent'),
                     ('quarter', 'fedpaq')]:
        A, B = summary.get(f'{ds}|{a_m}'), summary.get(f'{ds}|{b_m}')
        if not A or not B:
            continue
        for f in ['0.25', '0.5', '1.0']:
            key = f'{ds}|{a_m}-{b_m}|{f}'
            if A['failed_seeds'] or B['failed_seeds']:
                contrasts[key] = {'suppressed': 'numerical failure in a planned group'}
                continue
            contrasts[key] = paired(A['budget_by_seed'][f], B['budget_by_seed'][f])
        if not (A['failed_seeds'] or B['failed_seeds']):
            contrasts[f'{ds}|{a_m}-{b_m}|final'] = paired(A['final_by_seed'], B['final_by_seed'])

# ---- component study (historical stress), mechanism, availability ----
def grouped(stage, keys):
    g = defaultdict(list)
    for r in rows:
        if r['stage'] == stage:
            g[tuple(r[k] for k in keys)].append(r)
    out = {}
    for k, rr in g.items():
        out['|'.join(map(str, k))] = {
            'seeds': sorted(r['seed'] for r in rr), 'final': stats([r['final'] for r in rr]),
            'final_by_seed': {r['seed']: r['final'] for r in rr},
            'b50': stats([(lambda r: ([a for (_, b, a) in r['curve'] if b <= .5 * r['dense_horizon']] or [None])[-1])(r) for r in rr]),
            'b25': stats([(lambda r: ([a for (_, b, a) in r['curve'] if b <= .25 * r['dense_horizon']] or [None])[-1])(r) for r in rr]),
            'ratio': stats([r['total'] / r['dense_horizon'] for r in rr]),
            'down_share': stats([r['down'] / r['total'] for r in rr]),
            'b50_by_seed': {r['seed']: ([a for (_, b, a) in r['curve'] if b <= .5 * r['dense_horizon']] or [None])[-1] for r in rr},
            'b25_by_seed': {r['seed']: ([a for (_, b, a) in r['curve'] if b <= .25 * r['dense_horizon']] or [None])[-1] for r in rr},
            'mib': stats([r['total'] / MiB for r in rr]), 'retention': stats([st.mean(r['coords']) for r in rr])}
    return out


component = grouped('stress/main', ['method', 'alpha', 'participation'])
mechanism = grouped('mechanism', ['dataset', 'temperature', 'k0', 'kmin'])
availability = grouped('availability', ['method', 'calibration'])
architecture = grouped('architecture/main', ['method'])
scale = grouped('scale_main', ['method'])
for r_ in rows:     # traffic to the protocol's CIFAR-100 accuracy targets in the scale check (per seed; None if never reached)
    if r_['stage'] == 'scale_main':
        e = scale[r_['method']]
        for t in TARGETS['cifar100']:
            e.setdefault('to_target_by_seed', {}).setdefault(str(t), {})[r_['seed']] = to_target(r_, t)
for e in scale.values():
    e['to_target_gib'] = {t: (stats([v / 2 ** 30 for v in d.values()]) if all(v is not None for v in d.values()) else None)
                          for t, d in e['to_target_by_seed'].items()}

# paired component contrasts (gap_weighted vs others) per setting
comp_contrasts = {}
for a in [0.1, 0.5]:
    for p in [0.3, 1.0]:
        G = component.get(f'gap_weighted|{a}|{p}')
        for other in ['gap_sample', 'fixed10', 'fixed3', 'scheduled_topk_ef']:
            O = component.get(f'{other}|{a}|{p}')
            if G and O:
                comp_contrasts[f'{a}|{p}|gap_weighted-{other}'] = paired(G['final_by_seed'], O['final_by_seed'])

mech_contrasts = {}
for ds in ['fmnist', 'cifar100']:
    base = mechanism.get(f'{ds}|0.0|0.1|0.01')
    for tau in [0.1, 1.0, 10.0]:
        other = mechanism.get(f'{ds}|{tau}|0.1|0.01')
        if base and other:
            mech_contrasts[f'{ds}|tau{tau}-tau0'] = paired(other['final_by_seed'], base['final_by_seed'])

scale_contrasts = {}
if scale:
    for a_m, b_m in [('gap_weighted', 'fixed10'), ('gap_weighted', 'fp16'), ('fixed10', 'fp16'), ('fp16_64', 'fp16'), ('fp16_64', 'fedavg'),
                     ('fp16_64', 'fixed10'), ('fp16_64', 'gap_weighted'), ('fp16_64', 'less_frequent'), ('fp16', 'fedavg'), ('less_frequent', 'fedavg'),
                     ('fp16_64', 'int8up_64'), ('int8up_64', 'fedavg'), ('int8up_64', 'fp16'), ('int8up_64', 'less_frequent'),
                     ('int8up_64', 'fixed10'), ('int8up_64', 'gap_weighted'),
                     ('fp16_64', 'quarter'), ('quarter', 'fedavg'), ('quarter', 'less_frequent'), ('quarter', 'fp16'), ('int8up_64', 'quarter'),
                     ('quarter', 'fixed10'), ('quarter', 'gap_weighted')]:
        A, B = scale.get(a_m), scale.get(b_m)
        if A and B:
            for key in ('b25_by_seed', 'b50_by_seed', 'final_by_seed'):
                scale_contrasts[f'{a_m}-{b_m}|{key[:-8]}'] = paired(A[key], B[key])
scale_failed = [x for x in failures if x['stage'].endswith('scale_main') or x['stage'].endswith('scale_tune')]

# ---- rate sensitivity: the key configurations rerun at 0.3 on the grayscale tasks (stage rate03) ----
SENS_STAGES = ('major_revision/addendum_rate03', 'major_revision/addendum8_rate03', 'major_revision/addendumq_rate03')
sens_rows = [r for r in rows if r['stage'] == 'rate03']
sens_failed = defaultdict(list)
for x in failures:
    if x['stage'] in SENS_STAGES:
        sens_failed[(x['job'].get('dataset'), norm_job(x['job']))].append(x['job'].get('seed'))
sens, sens_contrasts, sens_shift = {}, {}, {}
g3 = defaultdict(list)
for r in sens_rows:
    g3[(r['dataset'], r['method'])].append(r)
for key in set(g3) | set(sens_failed):
    ds, m = key
    rr = sorted(g3.get(key, []), key=lambda r: r['seed'])
    assert all(r['lr'] == 0.3 for r in rr)
    if m == 'fedavg':
        assert all(r['total'] == ref[ds] for r in rr)
    sens[f'{ds}|{m}'] = {
        'seeds': [r['seed'] for r in rr], 'failed_seeds': sorted(sens_failed.get(key, [])), 'lr': sorted({r['lr'] for r in rr}),
        'final': stats([r['final'] for r in rr]), 'ratio': stats([r['total'] / ref[ds] for r in rr]),
        'down_share': stats([r['down'] / r['total'] for r in rr]),
        'budget': {str(f): stats([score(r, f) for r in rr]) for f in BUDGETS},
        'budget_by_seed': {str(f): {r['seed']: score(r, f) for r in rr} for f in BUDGETS},
        'final_by_seed': {r['seed']: r['final'] for r in rr}, 'rounds': sorted({r['rounds'] for r in rr})}
for ds in sorted({k.split('|')[0] for k in sens}):
    ms_ = sorted({k.split('|')[1] for k in sens if k.startswith(ds + '|')})
    pairs = [('fp16_64', b) for b in ms_ if b != 'fp16_64'] + [('fp16', 'fedavg'), ('less_frequent', 'fedavg'), ('int8_2way', 'int8up_64'),
                                                              ('int8up_64', 'fedavg'), ('int8_2way', 'fedavg'), ('matched_fp16', 'fedavg'),
                                                              ('quarter', 'fedavg'), ('quarter', 'less_frequent'), ('int8up_64', 'quarter')]
    for a_m, b_m in pairs:
        A, B = sens.get(f'{ds}|{a_m}'), sens.get(f'{ds}|{b_m}')
        if not A or not B:
            continue
        for f in ['0.25', '0.5', 'final']:
            key = f'{ds}|{a_m}-{b_m}|{f}'
            if A['failed_seeds'] or B['failed_seeds']:
                sens_contrasts[key] = {'suppressed': 'numerical failure in a planned group'}
            else:
                sens_contrasts[key] = paired(A['final_by_seed'], B['final_by_seed']) if f == 'final' else paired(A['budget_by_seed'][f], B['budget_by_seed'][f])
    for m in ms_:                                    # the same configuration at 0.3 minus at its selected rate, paired by seed
        A, B = sens[f'{ds}|{m}'], summary.get(f'{ds}|{m}')
        if B is None or A['failed_seeds'] or B['failed_seeds']:
            continue
        for f in ['0.25', '0.5', 'final']:
            sens_shift[f'{ds}|{m}|{f}'] = (paired(A['final_by_seed'], B['final_by_seed']) if f == 'final'
                                           else paired(A['budget_by_seed'][f], B['budget_by_seed'][f]))
out = {'sensitivity': sens, 'sensitivity_contrasts': sens_contrasts, 'sensitivity_shift': sens_shift,
       'scale_contrasts': scale_contrasts, 'scale_failures': scale_failed, 'reference_bytes': ref, 'summary': summary, 'contrasts': contrasts, 'component': component,
       'component_contrasts': comp_contrasts, 'mechanism': mechanism, 'mechanism_contrasts': mech_contrasts,
       'availability': availability, 'architecture': architecture, 'scale': scale, 'failures': failures}
OUT.write_text(json.dumps(out, indent=1))
print('groups', len(summary), 'contrasts', len(contrasts), 'failures', len(failures))
for f in failures:
    print('FAILURE', f['stage'], f['job'], f['status'], (f['error'] or '')[:60])
