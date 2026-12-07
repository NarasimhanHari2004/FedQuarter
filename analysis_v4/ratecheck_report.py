"""Summarize the rate check (ratecheck.py, ratecheck_b.py) into major_revision/ratecheck.json.

For every checked configuration: the stored holdout score at the selected rate (top of the grid),
the score one step above (0.3 on MNIST and Fashion-MNIST, 1.0 on CIFAR), and on the grayscale tasks
the score two steps above (1.0). A nonfinite loss is a numerical failure and has no score.
Calibration reruns at the selected rates show how closely this machine reproduces stored scores.

Usage: python ratecheck_report.py
"""
import json
import sys
from pathlib import Path

sys.argv = sys.argv[:1] + ['report']
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ratecheck as rc  # noqa: E402

GRAY = ['mnist', 'fmnist']
UP2 = 1.0


def index(stage):
    out = {}
    for r in json.loads((rc.REV / stage / 'index.json').read_text()):
        j = r['job']
        out[(j['dataset'], j.get('combo') or j['variant'], j['lr'])] = dict(r, stage=stage)
    jobs = json.loads((rc.REV / stage / 'jobs.json').read_text())
    assert len(out) == len(jobs) and all(r['status'] in ('completed', 'numerical_failure') for r in out.values()), stage
    return out


def entry(r):
    ok = r['status'] == 'completed'
    return {'status': r['status'], 'score': r['validation_score'] if ok else None, 'identity': r.get('identity'),
            'job_digest': rc.rr.fl.digest(r['job']), 'error': r.get('error'), 'stage': r['stage']}


def main():
    old, sel = rc.stored(), rc.selected()
    get = {}
    for stage in ('addendum_ratecheck', 'addendum8_ratecheck', 'addendum_ratecheck_b', 'addendum8_ratecheck_b'):
        get.update(index(stage))
    out = {'protocol': 'seed 1001, 20 periods, final size-weighted client-holdout accuracy; ties favour the smaller rate; no test data',
           'grids': {'gray': [0.01, 0.03, 0.1], 'cifar': [0.03, 0.1, 0.3]}, 'next_rate': rc.UP, 'second_rate_gray': UP2,
           'configs': {}, 'calibration': {}}
    for ds in rc.DS:
        for m in rc.METHODS:
            lr = sel[(ds, m)]
            assert lr == rc.TOP[ds], (ds, m, lr)
            base = old[(ds, m, lr)]
            e = {'selected_lr': lr, 'selected_score': base, 'steps': {}}
            rates = [rc.UP[ds]] + ([UP2] if ds in GRAY else [])
            for x in rates:
                s = entry(get[(ds, m, x)])
                s['minus_selected'] = None if s['score'] is None else s['score'] - base
                e['steps'][str(x)] = s
            scored = {lr: base, **{x: e['steps'][str(x)]['score'] for x in rates if e['steps'][str(x)]['score'] is not None}}
            best = max(scored.values())
            e['best_lr_extended'] = min(x for x, v in scored.items() if v == best)       # ties favour the smaller rate
            e['would_change'] = e['best_lr_extended'] != lr
            out['configs'][f'{ds}|{m}'] = e
    # quarter rounds (stacking_q.py: tuned in addendumq_tune, checked in addendumq_ratecheck with the same protocol)
    qsel_path = rc.REV / 'addendumq_selection.json'
    if (rc.REV / 'addendumq_ratecheck' / 'index.json').exists():
        qsel = json.loads(qsel_path.read_text())
        qget = index('addendumq_ratecheck')
        for ds in rc.DS:
            q = qsel[ds]['quarter']
            lr = q['lr']
            assert lr == rc.TOP[ds], (ds, 'quarter', lr)
            base = q['candidates'][str(lr)]
            e = {'selected_lr': lr, 'selected_score': base, 'steps': {}}
            rates = [rc.UP[ds]] + ([UP2] if ds in GRAY else [])
            for x in rates:
                s_ = entry(qget[(ds, 'quarter', x)])
                s_['minus_selected'] = None if s_['score'] is None else s_['score'] - base
                e['steps'][str(x)] = s_
            scored = {lr: base, **{x: e['steps'][str(x)]['score'] for x in rates if e['steps'][str(x)]['score'] is not None}}
            best = max(scored.values())
            e['best_lr_extended'] = min(x for x, v in scored.items() if v == best)
            e['would_change'] = e['best_lr_extended'] != lr
            out['configs'][f'{ds}|quarter'] = e
    for ds, m in rc.CALIBRATE:
        lr = sel[(ds, m)]
        r = get[(ds, m, lr)]
        out['calibration'][f'{ds}|{m}'] = {'lr': lr, 'stored': old[(ds, m, lr)], 'rerun': r['validation_score'],
                                           'difference': r['validation_score'] - old[(ds, m, lr)], 'identity': r['identity']}
    rc.rr.write(rc.REV / 'ratecheck.json', out)
    for k, v in out['configs'].items():
        steps = ' '.join(f"{x}:{'NF' if s['score'] is None else round(s['score'], 4)}" for x, s in v['steps'].items())
        print(k, v['selected_lr'], round(v['selected_score'], 4), steps, 'best', v['best_lr_extended'])
    for k, v in out['calibration'].items():
        print('calibration', k, round(v['stored'], 5), round(v['rerun'], 5), f"{v['difference']:+.5f}")


if __name__ == '__main__':
    main()
