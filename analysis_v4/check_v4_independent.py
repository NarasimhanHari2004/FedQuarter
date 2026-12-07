"""Independent check of the FedQuarter paper's tables: recompute every cell of the accuracy table (Table I), the
traffic-to-target table, and the scale table directly from the raw run folders (manifest.json, rounds.json,
result.json) and the study protocol, without collect_runs.py, results.py, or paper_v4.py, and compare them, and
the prose numbers listed below, with main.tex.

Usage: python -I check_v4_independent.py SET_2026_ROOT main.tex"""
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT, TEX = Path(sys.argv[1]), Path(sys.argv[2]).read_text()


def method_of(c):
    m = c['method']
    if m == 'fedavg':
        if c.get('wire_precision') == 'int8':
            return 'int8_2way' if c.get('local_steps') == 32 else 'int8_2way_64'
        if c.get('uplink_int8'):
            if c.get('wire_precision') == 'float32' and c.get('local_steps') == 64:
                return 'fedpaq'                    # FedPAQ: 8-bit uploads, 32-bit downloads
            return 'int8up_64' if c.get('local_steps') == 64 else 'int8up'
        return {('float16', 64): 'fp16_64', ('float16', 32): 'fp16', ('float32', 64): 'less_frequent', ('float32', 128): 'quarter'}.get(
            (c.get('wire_precision', 'float32'), c.get('local_steps')), 'fedavg')
    if m == 'fixed_topk_ef':
        if c.get('wire_precision') == 'float16':
            return 'matched_fp16'
        return 'fixed10' if c['k0'] == 0.1 else 'fixed_matched'
    if m == 'proposed':
        return None if c.get('no_error_feedback') else ('gap_sample' if c.get('aggregation') == 'sample' else 'gap_weighted')
    if m == 'feddst':
        return 'feddst80' if c.get('cached_masks') else 'feddst'
    return m


def load(folder):
    f = Path(folder)
    if not (f / 'result.json').exists():
        return None
    man = json.loads((f / 'manifest.json').read_text()); c = man['config']
    res = json.loads((f / 'result.json').read_text()); hist = json.loads((f / 'rounds.json').read_text())
    total = res['setup']['upload_bytes'] + res['setup']['download_bytes']
    down = res['setup']['download_bytes']
    curve = []
    for e in hist:
        total += e['upload_bytes'] + e['download_bytes']; down += e['download_bytes']
        if e['test_accuracy'] is not None:
            curve.append((total, 100 * e['test_accuracy']))
    assert total == res['total_application_bytes'], f
    return dict(ds=c['dataset'], m=method_of(c), seed=man['seed'], total=total, down=down, curve=curve,
                final=100 * res['test_accuracy'], N=c['num_clients'], part=c['participation'], model=c['model'])


def finished(stage_dir):
    jobs = json.loads((stage_dir / 'jobs.json').read_text())
    idx = json.loads((stage_dir / 'index.json').read_text()) if (stage_dir / 'index.json').exists() else []
    return len(idx) == len(jobs) and all(x['status'] in ('completed', 'numerical_failure') for x in idx)


def runs(patterns):
    out = []
    for p in patterns:
        for f in sorted(glob.glob(str(ROOT / p))):
            stage_dir = Path(f).parent.parent
            if stage_dir.name.startswith(('addendum8_', 'addendumq_', 'addendump_')) and not finished(stage_dir):
                continue      # an interrupted stage is left out as a whole, as in the paper
            r = load(f)
            if r and r['m']:
                out.append(r)
    return out


def at(r, limit):
    v = [a for b, a in r['curve'] if b <= limit]
    return v[-1] if v else None


def ms(xs):
    if any(x is None for x in xs):
        return '--'
    return f'{st.mean(xs):.2f}' + (f'$\\pm${st.stdev(xs):.2f}' if len(xs) > 1 else '')


def strip(cell):
    return re.sub(r'\\textbf\{([^}]*)\}', r'\1', cell).strip()


LABELS = {'FedQuarter (ours)': 'fp16_64', 'FedQuarter': 'fp16_64', 'FedQuarter-8 (ours)': 'int8up_64', 'FedQuarter-8': 'int8up_64',
          '8-bit two-way, EF down': 'int8_2way', '8-bit two-way': 'int8_2way', 'FP16 only': 'fp16', 'Half rounds only': 'less_frequent', 'Matched-EF + FP16 down': 'matched_fp16',
          'FedAvg': 'fedavg', 'FedProx': 'fedprox', 'SCAFFOLD': 'scaffold', 'PRIOR (global)': 'prior', 'DGC (per step)': 'dgc',
          'Top-K 10%, no EF': 'fixed_topk', 'Fixed-10-EF': 'fixed10', 'Scheduled-EF': 'scheduled_topk_ef', 'Matched-EF': 'fixed_matched',
          'GA-TopK': 'gap_sample', 'GA-TopK-GW': 'gap_weighted', 'FedDST 50%': 'feddst', 'FedDST 80%': 'feddst80',
          'Quarter rounds only': 'quarter', 'FedPAQ (8-bit up)': 'fedpaq'}


def label_key(cell):
    t = re.sub(r'~\\cite\{[^}]*\}', '', cell)          # the extended version cites the published baselines in their rows
    t = t.replace('\\fq{}', 'FedQuarter').replace('\\topk{}', 'Top-K').replace('\\oursgw{}', 'GA-TopK-GW').replace('\\ours{}', 'GA-TopK')
    t = strip(t)
    t = re.sub(r'\$\^\\(star|dagger)\$', '', t).replace('\\%', '%').replace('\\textbf{', '').replace('}', '').strip()
    return LABELS[t]


def table_rows(label):
    block = TEX[TEX.index('\\label{' + label + '}'):]
    block = block[block.index('\\midrule') + 8:block.index('\\bottomrule')]
    rows = {}
    for line in block.strip().splitlines():
        if line.startswith('\\multicolumn'):
            continue
        cells = [c.strip() for c in line.rstrip('\\').split(' & ')]
        rows[label_key(cells[0])] = [strip(c) for c in cells[1:]]
    return rows


bad = 0
# ---- Table I
main = runs(['strengthened_study/main/runs/*', 'strengthened_study/gray/main/runs/*', 'major_revision/main/runs/*', 'major_revision/addendum_main_*/runs/*',
             'major_revision/addendum8_main_*/runs/*', 'major_revision/addendum_fedavg_seeds/runs/*',
             'major_revision/addendumq_main_*/runs/*', 'major_revision/addendump_main_*/runs/*'])
keyset = [(r['ds'], r['m'], r['seed']) for r in main]
assert len(keyset) == len(set(keyset)), 'duplicate runs'
# runs that ended in a numerical failure have no result.json; the stage indexes record them
FAILED = set()
for idx in ([ROOT / 'major_revision/main/index.json'] + sorted((ROOT / 'major_revision').glob('addendum_main_*/index.json'))
            + sorted((ROOT / 'major_revision').glob('addendum8_main_*/index.json'))
            + sorted((ROOT / 'major_revision').glob('addendum_fedavg_seeds/index.json'))
            + sorted((ROOT / 'major_revision').glob('addendumq_main_*/index.json')) + sorted((ROOT / 'major_revision').glob('addendump_main_*/index.json'))):
    for rec in json.loads(idx.read_text()):
        if rec.get('status') not in (None, 'completed'):
            assert rec['status'] == 'numerical_failure', rec
            j = rec['job']; FAILED.add((j['dataset'], j.get('combo') or j.get('variant'), j['seed']))
print('numerical failures in the benchmark:', sorted(FAILED))
head = TEX[TEX.index('\\label{tab:main}'):]
DS = [d for d, n in [('mnist', 'MNIST'), ('fmnist', 'Fashion-MNIST'), ('cifar10', 'CIFAR-10'), ('cifar100', 'CIFAR-100')]
      if '{' + n + '}' in head[:head.index('\\midrule')]]
final_cols = 'Final' in head[:head.index('\\midrule')]
rowsI = table_rows('tab:main')
checked = 0
for key, cells in rowsI.items():
    expect_traffic, expect_down, expect = [], [], []
    for ds in DS:
        rr = sorted([r for r in main if r['ds'] == ds and r['m'] == key and r['N'] == 10 and r['part'] == 1.0], key=lambda r: r['seed'])
        fed = [r for r in main if r['ds'] == ds and r['m'] == 'fedavg']
        ref = fed[0]['total']; assert all(r['total'] == ref for r in fed)
        if not rr:                       # configuration not run on this dataset
            expect += ['n/r'] * (3 if final_cols else 2)
            continue
        expect_traffic.append(st.mean(r['total'] / ref for r in rr)); expect_down.append(100 * st.mean(r['down'] / r['total'] for r in rr))
        nf = sorted(sd for d_, m_, sd in FAILED if d_ == ds and m_ == key)
        if nf:
            cell = f'NF ({len(nf)}/{len(rr) + len(nf)})'
            expect += [cell, cell] + ([cell] if final_cols else [])
            continue
        expect += [ms([at(r, 0.25 * ref) for r in rr]), ms([at(r, 0.5 * ref) for r in rr])] + ([ms([r['final'] for r in rr])] if final_cols else [])
    nd = 1 if key == 'dgc' else 2
    tr = f'{min(expect_traffic):.{nd}f}' if f'{min(expect_traffic):.{nd}f}' == f'{max(expect_traffic):.{nd}f}' else f'{min(expect_traffic):.{nd}f}--{max(expect_traffic):.{nd}f}'
    dn = f'{min(expect_down):.0f}' if f'{min(expect_down):.0f}' == f'{max(expect_down):.0f}' else f'{min(expect_down):.0f}--{max(expect_down):.0f}'
    for got, want in zip(cells, [tr, dn] + expect):
        checked += 1
        if got != want:
            bad += 1; print('TABLE I MISMATCH', key, got, want)
print('Table I cells checked:', checked)

# ---- ablation table (four-dataset layout only)
if '\\label{tab:ablation}' in TEX:
    checked = 0
    for key, cells in table_rows('tab:ablation').items():
        tr, fins = [], []
        for ds in DS:
            rr = [r for r in main if r['ds'] == ds and r['m'] == key and r['N'] == 10 and r['part'] == 1.0]
            ref = [r for r in main if r['ds'] == ds and r['m'] == 'fedavg'][0]['total']
            if not rr:
                fins.append('n/r')
                continue
            tr.append(st.mean(r['total'] / ref for r in rr))
            fins.append('NF' if any(d_ == ds and m_ == key for d_, m_, _ in FAILED) else ms([r['final'] for r in rr]))
        trs = f'{min(tr):.2f}' if f'{min(tr):.2f}' == f'{max(tr):.2f}' else f'{min(tr):.2f}--{max(tr):.2f}'
        for got, want in zip(cells, [trs] + fins):
            checked += 1
            if got != want:
                bad += 1; print('ABLATION TABLE MISMATCH', key, got, want)
    print('Ablation table cells checked:', checked)

# ---- scale table
scale = runs(['major_revision/scale_main/runs/*', 'major_revision/addendum_scale/runs/*', 'major_revision/addendum8_scale/runs/*',
              'major_revision/addendumq_scale/runs/*'])
fed = [r for r in scale if r['m'] == 'fedavg']
ref = fed[0]['total']; assert all(r['total'] == ref for r in fed)
rowsII = table_rows('tab:scale')
checked = 0
for key, cells in rowsII.items():
    rr = sorted([r for r in scale if r['m'] == key], key=lambda r: r['seed'])
    assert [r['seed'] for r in rr] == [92, 93, 94] and all(r['N'] == 100 and r['part'] == 0.1 and r['model'] == 'wide_mlp' for r in rr)
    want = [f"{st.mean(r['total'] / ref for r in rr):.2f}", ms([at(r, 0.25 * ref) for r in rr]), ms([at(r, 0.5 * ref) for r in rr]), ms([r['final'] for r in rr])]
    for got, w in zip(cells, want):
        checked += 1
        if got != w:
            bad += 1; print('SCALE TABLE MISMATCH', key, got, w)
print('Scale table cells checked:', checked)

# ---- a few prose numbers, recomputed from the raw runs
def mean_at(ds, m, f):
    rr = [r for r in main if r['ds'] == ds and r['m'] == m]
    ref = [r for r in main if r['ds'] == ds and r['m'] == 'fedavg'][0]['total']
    return st.mean(at(r, f * ref) if f != 'final' else r['final'] for r in rr)


fq = [f"{mean_at(ds, 'fp16_64', 0.25):.2f}" for ds in DS]
fa = [f"{mean_at(ds, 'fedavg', 0.25):.2f}" for ds in DS]
def lst(xs):
    return ' and '.join(xs) if len(xs) <= 2 else ', '.join(xs[:-1]) + ', and ' + xs[-1]


for want in [f"reaching {lst(fq)}\\% on", f"through its schedule, reaches {lst(fa)}\\%"]:
    if want not in TEX:
        bad += 1; print('PROSE MISMATCH', want)

WORD = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve']
TQ = 2.7764451051977987          # t quantile 0.975 with 4 degrees of freedom (five pairs)


def r2(x):
    return float(f'{x:.2f}')


def rng1(xs):
    a, b = f'{min(xs):.1f}', f'{max(xs):.1f}'
    return a if a == b else f'{a}--{b}'


def paired_ci(xs):
    m = st.mean(xs); h = TQ * st.stdev(xs) / len(xs) ** 0.5
    return m - h, m + h


# ---- the two controls of the 25% budget, recomputed from the raw runs: quarter rounds alone and FedPAQ
if any(r['m'] == 'quarter' for r in main) and any(r['m'] == 'fedpaq' for r in main):
    def pool(ds, m):
        return sorted([r for r in main if r['ds'] == ds and r['m'] == m and r['N'] == 10 and r['part'] == 1.0], key=lambda r: r['seed'])

    def refb(ds):
        return [r for r in main if r['ds'] == ds and r['m'] == 'fedavg'][0]['total']

    def disp(ds, m, f):          # displayed mean of Table I (two decimals)
        return r2(st.mean(r['final'] if f == 'final' else at(r, f * refb(ds)) for r in pool(ds, m)))

    def pair(ds, a, b, f):       # paired differences a - b over the shared seeds
        A = {r['seed']: (r['final'] if f == 'final' else at(r, f * refb(ds))) for r in pool(ds, a)}
        B = {r['seed']: (r['final'] if f == 'final' else at(r, f * refb(ds))) for r in pool(ds, b)}
        return [A[k] - B[k] for k in sorted(set(A) & set(B))]

    def ci_any(xs):
        n = len(xs); m = st.mean(xs); h = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}[n] * st.stdev(xs) / n ** 0.5
        return m - h, m + h

    f2 = lambda xs: lst([f'{x:.2f}' for x in xs])
    rng0 = lambda xs: f'{min(xs):.0f}' if f'{min(xs):.0f}' == f'{max(xs):.0f}' else f'{min(xs):.0f}--{max(xs):.0f}'
    rng1b = lambda xs: f'{min(xs):.1f}' if f'{min(xs):.1f}' == f'{max(xs):.1f}' else f'{min(xs):.1f}--{max(xs):.1f}'
    wants_c = []
    # Section VI-A: quarter rounds alone is the closest ablation and trails FedQuarter on every dataset
    ql = [disp(ds, 'fp16_64', 0.25) - disp(ds, 'quarter', 0.25) for ds in DS]
    assert all(x > 0 for x in ql), ql
    qw = [sum(x > 0 for x in pair(ds, 'fp16_64', 'quarter', 0.25)) for ds in DS]
    wants_c.append(f"The closest ablation, quarter rounds alone, whose schedule also ends within this budget, is {f2(ql)} points behind "
                   f"(\\fq{{}} is ahead in {lst([WORD[w] for w in qw])} of five pairs).")
    pl = [disp(ds, 'fp16_64', 0.25) - disp(ds, 'fedpaq', 0.25) for ds in DS]
    wants_c.append(f"The strongest baseline (FedPAQ) trails by {f2(pl)} points")
    # Section VI-B: final accuracy of quarter rounds alone against FedAvg and FedQuarter
    qr = [100 * st.mean(r['total'] / refb(ds) for r in pool(ds, 'quarter')) for ds in DS]
    qf = [disp(ds, 'fedavg', 'final') - disp(ds, 'quarter', 'final') for ds in DS]
    qq = [disp(ds, 'fp16_64', 'final') - disp(ds, 'quarter', 'final') for ds in DS]
    assert all(x > 0 for x in qf + qq), (qf, qq)
    excl = [n for ds, n in zip(DS, ['MNIST', 'Fashion-MNIST', 'CIFAR-10', 'CIFAR-100']) if ci_any(pair(ds, 'fp16_64', 'quarter', 'final'))[0] > 0]
    tail_ = (f" (the interval excludes zero on {lst(excl)})" if excl and len(excl) < len(DS) else (' (every interval excludes zero)' if excl else ' (no interval excludes zero)'))
    wants_c.append(f"Halving the rounds twice instead (quarter rounds alone, {rng0(qr)}\\% of FedAvg's traffic) ends {f2(qf)} points below FedAvg and "
                   f"{f2(qq)} points below \\fq{{}}{tail_}.")
    # Section VI-C: FedPAQ
    pr = [100 * st.mean(r['total'] / refb(ds) for r in pool(ds, 'fedpaq')) for ds in DS]
    pdn = [100 * st.mean(r['down'] / r['total'] for r in pool(ds, 'fedpaq')) for ds in DS]
    p8 = max(abs(st.mean(pair(ds, 'int8up_64', 'fedpaq', 'final'))) for ds in DS)
    assert all(len(pair(ds, 'int8up_64', 'fedpaq', 'final')) == 3 for ds in DS)
    pf = [100 * sum(b <= 0.25 * refb(ds) for b, _ in r['curve']) / len(r['curve']) for ds in DS for r in pool(ds, 'fedpaq')]
    wants_c.append(f"FedPAQ~\\cite{{reisizadeh2020fedpaq}} uploads the same 8-bit code but downloads the 32-bit model, so it sends {rng1b(pr)}\\% of FedAvg's "
                   f"traffic, {rng0(pdn)}\\% of it downstream. Its final accuracy is within {p8:.2f} points of \\fq{{}}-8's (three paired seeds), but its 32-bit "
                   f"downloads bring it to the 25\\% budget after {rng0(pf)}\\% of its rounds, before its rate has fully decayed, so it trails \\fq{{}} there")
    for want in wants_c:
        if want not in TEX:
            bad += 1; print('CONTROL PROSE MISMATCH', want)
    print('control prose checked:', len(wants_c), 'statements')

# ---- traffic until test accuracy first reaches a target of the study protocol (tab:target)
if '\\label{tab:target}' in TEX:
    PROT = json.loads((ROOT / 'major_revision/protocol.json').read_text())['targets']

    def first_hit(r, t):
        v = [b for b, a in r['curve'] if a >= t]
        return v[0] if v else None

    # the baselines are the rows of Table I's two baseline groups, FedAvg aside
    blk = TEX[TEX.index('\\label{tab:main}'):]
    blk = blk[blk.index('\\midrule') + 8:blk.index('\\bottomrule')]
    group, BASE, ALL = None, [], []
    for line in blk.strip().splitlines():
        if line.startswith('\\multicolumn'):
            group = re.search(r'\\textit\{(.*)\}\}', line).group(1)
            continue
        k = label_key(line.split(' & ')[0]); ALL.append(k)
        if group in ('Dense baselines', 'Sparse baselines') and k != 'fedavg':
            BASE.append(k)
    assert len(BASE) == (13 if 'fedpaq' in BASE else 12), BASE

    def tt(pool, ds, m, t, unit):         # mean traffic to t over the seeds of Table I; None if a seed failed or missed t
        rr = [r for r in pool if r['ds'] == ds and r['m'] == m]
        if not rr or any(d_ == ds and m_ == m for d_, m_, _ in FAILED):
            return None
        v = [first_hit(r, t) for r in rr]
        return None if any(x is None for x in v) else st.mean(x / unit for x in v)

    thead = TEX[TEX.index('\\label{tab:target}'):]
    thead = thead[thead.index('\\toprule'):thead.index('\\midrule')]
    COLS = ['fedavg', 'fp16', 'less_frequent'] + (['quarter'] if 'Quarter' in thead else []) + ['fp16_64', 'int8up_64', 'best']
    NM = {'fixed10': 'Fixed-10-EF', 'feddst80': 'FedDST-80', 'fixed_matched': 'Matched-EF', 'scheduled_topk_ef': 'Scheduled-EF', 'fedprox': 'FedProx',
          'scaffold': 'SCAFFOLD', 'prior': 'PRIOR', 'dgc': 'DGC', 'gap_sample': 'GA-TopK', 'gap_weighted': 'GA-TopK-GW', 'feddst': 'FedDST-50', 'fedpaq': 'FedPAQ'}
    DSL = {'MNIST': 'mnist', 'F-MNIST': 'fmnist', 'CIFAR-10': 'cifar10', 'CIFAR-100': 'cifar100'}
    bench = [r for r in main if r['N'] == 10 and r['part'] == 1.0]
    blk = TEX[TEX.index('\\label{tab:target}'):]
    blk = blk[blk.index('\\midrule') + 8:blk.index('\\bottomrule')]
    checked, best_names, fac = 0, [], {'fa': [], 'bb': [], 'q8': [], '2w': []}
    for line in [x for x in blk.strip().splitlines() if x.strip() != '\\midrule']:
        cells = [c.strip() for c in line.rstrip('\\').split(' & ')]
        mt = re.match(r'(.*) \((\d+)\\%\)(, GiB)?$', cells[0]); name, t = mt.group(1), int(mt.group(2))
        if name == 'Scale':
            pool, ds, unit, nd = scale, 'cifar100', 2 ** 30, 2
        else:
            pool, ds, unit, nd = bench, DSL[name], 2 ** 20, 1
        fed_rr = [r for r in pool if r['ds'] == ds and r['m'] == 'fedavg']
        # the row's target is the highest protocol target that every FedAvg seed reaches
        assert t == max(x for x in PROT[ds] if all(first_hit(r, x) is not None for r in fed_rr)), (name, t)
        cand = [(tt(pool, ds, m, t, unit), m) for m in BASE if tt(pool, ds, m, t, unit) is not None]
        bv, bm = min(cand); best_names.append(NM[bm])
        vals = [bv if m == 'best' else tt(pool, ds, m, t, unit) for m in COLS]
        V = dict(zip(COLS, vals))
        lo = f'{min(v for v in vals if v is not None):.{nd}f}'
        for got, v in zip(cells[1:], vals):
            want = '--' if v is None else f'{v:.{nd}f}'
            checked += 1
            if strip(got) != want or (got.startswith('\\textbf') != (want == lo)):
                bad += 1; print('TARGET TABLE MISMATCH', name, got, want)
        if name != 'Scale':
            q = tt(pool, ds, 'fp16_64', t, unit)
            below = sorted(m for m in ALL if tt(pool, ds, m, t, unit) is not None and tt(pool, ds, m, t, unit) < q)
            assert below == ['int8_2way', 'int8up_64'], (name, below)       # "only the 8-bit configurations need less"
            fac['fa'].append(V['fedavg'] / q); fac['bb'].append(bv / q); fac['q8'].append(V['fedavg'] / V['int8up_64'])
            fac['2w'].append(vals[0] / tt(pool, ds, 'int8_2way', t, unit))
        else:
            sc_t, sc_f = t, V['fedavg'] / V['fp16_64']
            nxt = min(x for x in PROT['cifar100'] if x > t)
            n_fa = sum(first_hit(r, nxt) is not None for r in fed_rr)
            n_fq = sum(first_hit(r, nxt) is not None for r in pool if r['m'] == 'fp16_64')
    print('Traffic-to-target cells checked:', checked)
    fulls = [st.mean(r['total'] for r in bench if r['ds'] == ds and r['m'] == 'fedavg') / 2 ** 20 for ds in DS]
    wants = ['Full FedAvg runs send ' + lst([f'{x:,.0f}' for x in fulls]) + f" MiB ({ref / 2 ** 30:.1f}\\,GiB in the scale check)",
             '$^\\ddagger$Least-traffic baseline by row: ' + ', '.join(best_names) + '.',
             f"\\fq{{}} needs {rng1(fac['fa'])} times less traffic than FedAvg and {rng1(fac['bb'])} times less than the least-traffic baseline; only \\fq{{}}-8 "
             f"and the stateful 8-bit scheme need less, {rng1(fac['q8'])} and {rng1(fac['2w'])} times less than FedAvg.",
             f"In the scale check, \\fq{{}} reaches {sc_t}\\% with {sc_f:.1f} times less traffic than FedAvg, but "
             + (f"none of its seeds reaches {nxt}\\%" if n_fq == 0 else f"only {WORD[n_fq]} of its seeds reach {nxt}\\%")
             + f", which {WORD[n_fa]} of the three FedAvg seeds do.",
             f"To reach preset accuracy targets, it needs {rng1(fac['fa'])} times less traffic than FedAvg.",
             f"It reached the preset accuracy targets with {rng1(fac['fa'])} times less traffic than FedAvg."]
    for want in wants:
        if want not in TEX:
            bad += 1; print('TARGET PROSE MISMATCH', want)
    print('traffic-to-target prose checked:', len(wants), 'statements')

# ---- rate check above the grids: holdout scores recomputed from the raw tuning folders
def holdout(folder):
    man = json.loads((folder / 'manifest.json').read_text()); res = json.loads((folder / 'result.json').read_text())
    sizes = [len(x) for x in man['holdout_indices']]
    return 100 * sum(n * a for n, a in zip(sizes, res['client_holdout_accuracy']) if n) / sum(sizes)


def tuning(patterns):
    out = {}
    for p in patterns:
        for f in sorted(glob.glob(str(ROOT / p))):
            f = Path(f)
            if not (f / 'result.json').exists():
                continue
            man = json.loads((f / 'manifest.json').read_text()); c = man['config']
            if not c.get('validation_only') or man['seed'] != 1001 or not method_of(c):
                continue
            key = (c['dataset'], method_of(c), c['lr'])
            out.setdefault(key, []).append((str(f), holdout(f)))
    return out


assert 'Section~\\ref{sec:rate} repeats' in TEX, 'rate-check paragraph not found'
if True:
    RC10 = ['fp16_64', 'int8up_64', 'int8_2way', 'fp16', 'less_frequent', 'matched_fp16', 'fedavg', 'fixed_matched', 'fixed10', 'scheduled_topk_ef']
    HAVE_QRC = (ROOT / 'major_revision/addendumq_ratecheck/index.json').exists()
    if HAVE_QRC:
        RC10 = RC10 + ['quarter']
    old_t = tuning(['major_revision/tune/runs/*', 'major_revision/addendum_tune_*/runs/*', 'major_revision/addendum8_tune_*/runs/*',
                    'strengthened_study/gray/tune/runs/*', 'strengthened_study/tune/runs/*', 'major_revision/addendumq_tune/runs/*'])
    new_t = tuning(['major_revision/addendum_ratecheck/runs/*', 'major_revision/addendum8_ratecheck/runs/*', 'major_revision/addendumq_ratecheck/runs/*'])
    gains = []
    for ds in ['mnist', 'fmnist']:
        for m in RC10:
            (a,), (b,) = old_t[(ds, m, 0.1)], new_t[(ds, m, 0.3)]
            gains.append(b[1] - a[1])
    want = f"by {min(gains):.2f}--{max(gains):.2f} points of holdout accuracy"
    if want not in TEX:
        bad += 1; print('PROSE MISMATCH', want)
    # every run at 1.0 ended in a numerical failure (stage indexes), on every dataset and for every checked configuration
    seen = set()
    for stage in ['addendum_ratecheck', 'addendum8_ratecheck', 'addendum_ratecheck_b', 'addendum8_ratecheck_b'] + (['addendumq_ratecheck'] if HAVE_QRC else []):
        for rec in json.loads((ROOT / 'major_revision' / stage / 'index.json').read_text()):
            j = rec['job']
            if j['lr'] == 1.0:
                assert rec['status'] == 'numerical_failure', rec['job']
                seen.add((j['dataset'], j.get('combo') or j['variant']))
    assert seen == {(ds, m) for ds in ['mnist', 'fmnist', 'cifar10', 'cifar100'] for m in RC10}, len(seen)
    # calibration: FedAvg's tuning run at the selected rate, rerun on the second machine
    cal = []
    for ds in ['cifar10', 'cifar100']:
        (a,) = [x for x in old_t[(ds, 'fedavg', 0.3)] if 'strengthened_study' in x[0]]
        (b,) = [x for x in new_t[(ds, 'fedavg', 0.3)]]
        cal.append(abs(b[1] - a[1]))
    for ds in ['mnist', 'fmnist']:
        (a,) = old_t[(ds, 'fedavg', 0.1)]; (b,) = new_t[(ds, 'fedavg', 0.1)]
        assert abs(b[1] - a[1]) < 0.01
    COMPACT = 'quarter rounds alone' in TEX and 'FedPAQ' in TEX          # the paper's compact wording once both controls are in
    want = (f"but by {cal[0]:.2f} and {cal[1]:.2f} on CIFAR-10/100" if COMPACT else f"CIFAR-10/100 scores moved by {cal[0]:.2f} and {cal[1]:.2f} points")
    if want not in TEX:
        bad += 1; print('PROSE MISMATCH', want)
    print('rate check prose checked: gains', f'{min(gains):.2f}--{max(gains):.2f}', 'calibration', [round(x, 2) for x in cal])

# ---- grayscale reruns at rate 0.3: the numbers of Section VI-E, recomputed from the raw reruns
assert 'At rate 0.3 (five seeds)' in TEX, 'rate-0.3 paragraph not found'
if True:
    sens = runs(['major_revision/addendum_rate03/runs/*', 'major_revision/addendum8_rate03/runs/*', 'major_revision/addendumq_rate03/runs/*'])
    NINE = ['fp16_64', 'int8up_64', 'fp16', 'less_frequent', 'matched_fp16', 'int8_2way', 'fedavg', 'fixed_matched', 'fixed10']
    if any(r['m'] == 'quarter' for r in sens):
        NINE = NINE + ['quarter']             # quarter rounds alone, rerun at 0.3 too (stage addendumq_rate03)
    GR, GN = ['mnist', 'fmnist'], {'mnist': 'MNIST', 'fmnist': 'Fashion-MNIST'}
    LB = {'fp16_64': '\\fq{}', 'int8up_64': '\\fq{}-8', 'fp16': 'FP16 alone', 'less_frequent': 'half rounds alone', 'matched_fp16': 'Matched-EF with an FP16 downlink',
          'int8_2way': 'the stateful 8-bit scheme', 'fedavg': 'FedAvg', 'fixed_matched': 'Matched-EF', 'fixed10': 'Fixed-10-EF', 'quarter': 'quarter rounds alone'}
    new, old, refg = {}, {}, {}
    for ds in GR:
        refg[ds] = [r for r in main if r['ds'] == ds and r['m'] == 'fedavg'][0]['total']
        for m in NINE:
            new[ds, m] = sorted([r for r in sens if r['ds'] == ds and r['m'] == m], key=lambda r: r['seed'])
            old[ds, m] = sorted([r for r in main if r['ds'] == ds and r['m'] == m and r['N'] == 10 and r['part'] == 1.0], key=lambda r: r['seed'])
            assert [r['seed'] for r in new[ds, m]] == [52, 53, 54, 55, 56], (ds, m)

    def val(runs_, ds, f):            # displayed mean (two decimals)
        return r2(st.mean(r['final'] if f == 'final' else at(r, f * refg[ds]) for r in runs_))

    def pdiffs(ds, a, b, f):          # paired by seed at 0.3
        return [(ra['final'] - rb['final']) if f == 'final' else (at(ra, f * refg[ds]) - at(rb, f * refg[ds])) for ra, rb in zip(new[ds, a], new[ds, b])]

    sgn = lambda x: f'${x:+.2f}$'
    gains = [val(new[ds, m], ds, 0.25) - val(old[ds, m], ds, 0.25) for m in NINE for ds in GR]
    fqg = [val(new[ds, 'fp16_64'], ds, 0.25) - val(old[ds, 'fp16_64'], ds, 0.25) for ds in GR]
    wants = [f"every configuration improves at the 25\\% budget, by {min(gains):.2f}--{max(gains):.2f} points; \\fq{{}} gains {fqg[0]:.2f} and {fqg[1]:.2f} points and reaches "
             f"{val(new['mnist', 'fp16_64'], 'mnist', 0.25):.2f} and {val(new['fmnist', 'fp16_64'], 'fmnist', 0.25):.2f}\\% on MNIST and Fashion-MNIST."]
    OLD9 = [m for m in NINE if m not in ('int8up_64', 'int8_2way')]
    order = {ds: sorted(OLD9, key=lambda m: -val(new[ds, m], ds, 0.25)) for ds in GR}
    assert all(order[ds][0] == 'fp16_64' for ds in GR)
    sec = [order[ds][1] for ds in GR]
    lead = [val(new[ds, 'fp16_64'], ds, 0.25) - val(new[ds, m], ds, 0.25) for ds, m in zip(GR, sec)]
    wins = [sum(x > 0 for x in pdiffs(ds, 'fp16_64', m, 0.25)) for ds, m in zip(GR, sec)]
    who = LB[sec[0]] if sec[0] == sec[1] else f"the runner-up ({LB[sec[0]]} on MNIST and {LB[sec[1]]} on Fashion-MNIST)"
    wants.append(f"It leads {who} by {lead[0]:.2f} and {lead[1]:.2f} points (ahead in {WORD[wins[0]]} and {WORD[wins[1]]} of five pairs).")
    q8 = [val(new[ds, 'int8up_64'], ds, 0.25) - val(new[ds, 'fp16_64'], ds, 0.25) for ds in GR]
    q8ci = {ds: paired_ci(pdiffs(ds, 'int8up_64', 'fp16_64', 0.25)) for ds in GR}
    excl = [ds for ds in GR if not (q8ci[ds][0] <= 0 <= q8ci[ds][1])]
    assert excl == ['mnist'] and min(abs(x) for x in q8ci['mnist']) < 0.01, q8ci       # "narrowly excludes zero on MNIST"
    d2 = [val(new[ds, 'int8_2way'], ds, 0.25) - val(new[ds, 'fp16_64'], ds, 0.25) for ds in GR]
    if not COMPACT:
        wants.append(f"\\fq{{}}-8 stays within {max(abs(x) for x in q8):.2f} points of \\fq{{}} ({sgn(q8[0])} and {sgn(q8[1])}; the interval narrowly excludes zero "
                     f"on MNIST), and the stateful 8-bit scheme is {d2[0]:.2f} and {d2[1]:.2f} points above it.")
    fp50 = [val(new[ds, 'fp16'], ds, 0.5) - val(new[ds, 'fp16_64'], ds, 0.5) for ds in GR]
    assert all(x > 0 for x in fp50) and f'{fp50[0]:.2f}' == f'{fp50[1]:.2f}'
    ff = [val(new[ds, 'fp16_64'], ds, 'final') - val(new[ds, 'fedavg'], ds, 'final') for ds in GR]
    zero = [ds for ds in GR if paired_ci(pdiffs(ds, 'fp16_64', 'fedavg', 'final'))[0] <= 0 <= paired_ci(pdiffs(ds, 'fp16_64', 'fedavg', 'final'))[1]]
    assert zero == ['fmnist'], zero
    wants.append(f"At 50\\%, FP16 alone again leads \\fq{{}}, by {fp50[0]:.2f} points on both tasks." + ('' if COMPACT else
                 f" The final accuracy of \\fq{{}} differs from FedAvg's by {sgn(ff[0])} and {sgn(ff[1])} points over five paired seeds "
                 "(the interval contains zero only on Fashion-MNIST)."))
    # ranks at 25%: Table I order and rerun order agree up to adjacent swaps
    pairs, gap = {}, 0.0
    for ds in GR:
        vo = {m: val(old[ds, m], ds, 0.25) for m in NINE}; vn = {m: val(new[ds, m], ds, 0.25) for m in NINE}
        o = sorted(NINE, key=lambda m: (-vo[m], NINE.index(m))); n = sorted(NINE, key=lambda m: (-vn[m], NINE.index(m)))
        k = 0
        while k < len(o):
            if o[k] == n[k]:
                k += 1
                continue
            assert k + 1 < len(o) and o[k] == n[k + 1] and o[k + 1] == n[k], (ds, o, n)
            pr = tuple(sorted((o[k], o[k + 1]), key=NINE.index)); pairs.setdefault(pr, []).append(ds)
            gap = max(gap, abs(vo[o[k]] - vo[o[k + 1]]), abs(vn[o[k]] - vn[o[k + 1]])); k += 2
    cap = lambda x: x[0].upper() + x[1:] if x[0].isalpha() else x
    plist = '; '.join(cap(LB[a]) + ' and ' + LB[b] + (' on both tasks' if len(v) == 2 else ' on ' + GN[v[0]]) for (a, b), v in pairs.items())
    wants.append(f"Apart from swaps between configurations within {gap:.2f} points of each other" + ('' if COMPACT else f" ({plist})")
                 + f", the {WORD[len(NINE)]} configurations rank at the 25\\% budget as in Table~\\ref{{tab:main}}.")
    for want in wants:
        if want not in TEX:
            bad += 1; print('RATE PROSE MISMATCH', want)
    print('rate 0.3 prose checked:', len(wants), 'statements')

# ---- Table III: grayscale reruns at rate 0.3 (means only)
if '\\label{tab:rate}' in TEX:
    sens = runs(['major_revision/addendum_rate03/runs/*', 'major_revision/addendum8_rate03/runs/*'])
    checked = 0
    for key, cells in table_rows('tab:rate').items():
        want = []
        for ds in ['mnist', 'fmnist']:
            rr = sorted([r for r in sens if r['ds'] == ds and r['m'] == key], key=lambda r: r['seed'])
            assert [r['seed'] for r in rr] == [52, 53, 54, 55, 56], (ds, key)
            ref = [r for r in main if r['ds'] == ds and r['m'] == 'fedavg'][0]['total']
            want += [f"{st.mean(at(r, 0.25 * ref) for r in rr):.2f}", f"{st.mean(at(r, 0.5 * ref) for r in rr):.2f}", f"{st.mean(r['final'] for r in rr):.2f}"]
        for got, w in zip(cells, want):
            checked += 1
            if got != w:
                bad += 1; print('TABLE III (RATE) MISMATCH', key, got, w)
        assert len(cells) == len(want), (key, cells)
    print('Table III (rate 0.3) cells checked:', checked)
print('ALL TABLE CELLS AND CHECKED PROSE MATCH' if bad == 0 else f'{bad} MISMATCHES')
