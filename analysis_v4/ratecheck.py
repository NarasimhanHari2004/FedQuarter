"""Rate check one step above each tuning grid (client holdouts only; no test data).

Every selected rate of the configurations below sits at the top of its half-decade grid
({0.01, 0.03, 0.1} for MNIST and Fashion-MNIST, {0.03, 0.1, 0.3} for CIFAR). This check repeats
the tuning protocol (seed 1001, 20 periods, final size-weighted client-holdout accuracy, ties
favour the smaller rate) at the next rate of the grid: 0.3 and 1.0.

Configurations: FedQuarter (fp16_64), FedQuarter-8 (int8up_64), the stateful 8-bit scheme
(int8_2way), the three ablations (fp16, less_frequent, matched_fp16), FedAvg, and the three
strongest sparse baselines (fixed_matched, fixed10, scheduled_topk_ef).
Calibration: FedAvg on every dataset, and Fixed-10-EF and Scheduled-EF on MNIST, are rerun at their
selected rates, because their stored scores come from the original study's launcher.

Stages: addendum_ratecheck (frozen v8 runner) and addendum8_ratecheck (v9 = v8 + int8 codec,
8-bit configurations only).

Usage: python ratecheck.py v8 | v9   (ratecheck_b.py runs the second grayscale step; ratecheck_report.py summarizes both)
"""
import json
import os
import sys
from pathlib import Path

MODE = sys.argv[1] if len(sys.argv) > 1 else ''
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'major_revision' / 'experiments'))
import run_addendum  # noqa: F401,E402  (installs the override-aware argument builder)
import run_revision as rr  # noqa: E402
import stacking  # noqa: E402
if MODE == 'v9':   # module level, so the spawned workers (which re-import this file with the same argv) use v9 too
    import stacking8  # noqa: E402,F401  (sets rr.fl = fl_review_v9)

WORK = Path(__file__).resolve().parents[1]
REV = WORK / 'major_revision'
SS = WORK / 'strengthened_study'
DATA = Path(os.environ.get('DATA_DIR', str(Path(__file__).resolve().parents[1] / 'datasets')))
WORKERS = int(os.environ.get('WORKERS', '2'))
DS = ['mnist', 'fmnist', 'cifar10', 'cifar100']
UP = {'mnist': 0.3, 'fmnist': 0.3, 'cifar10': 1.0, 'cifar100': 1.0}       # next rate of each half-decade grid
TOP = {'mnist': 0.1, 'fmnist': 0.1, 'cifar10': 0.3, 'cifar100': 0.3}      # top of each grid
RET = json.loads((REV / 'matched_retention.json').read_text())
OLD_ORIGINAL = ['fedavg', 'fixed10', 'scheduled_topk_ef']                  # tuned by the original study's launcher
REVISION = ['fp16', 'less_frequent', 'fixed_matched']                       # tuned in major_revision/tune
STACKED = ['fp16_64', 'matched_fp16']                                       # tuned in addendum_tune_*
EIGHT = ['int8up_64', 'int8_2way']                                          # tuned in addendum8_tune_*
METHODS = STACKED + EIGHT + REVISION + OLD_ORIGINAL
CALIBRATE = [(ds, 'fedavg') for ds in DS] + [('mnist', 'fixed10'), ('mnist', 'scheduled_topk_ef')]
KW = dict(validation_only=True, eval_every=5)


def make(ds, m, lr):
    if m in STACKED:
        return stacking.make(ds, m, lr, 1001, 20, **KW)
    if m in EIGHT:
        import stacking8
        return stacking8.make(ds, m, lr, 1001, 20, **KW)
    if m in REVISION:
        return rr.job(ds, m, lr, 1001, 20, retention=RET[ds], **KW)      # exactly as major_revision/tune
    return rr.job(ds, m, lr, 1001, 20, **KW)


def stored():
    """Holdout score of every rate tried during the original selections, from the stored tuning records."""
    out = {}
    for r in json.loads((REV / 'tune' / 'index.json').read_text()):
        j = r['job']
        if r['status'] == 'completed':
            out[(j['dataset'], j['variant'], j['lr'])] = r['validation_score']
    for name in ('addendum_selection.json', 'addendum8_selection.json'):
        for ds, block in json.loads((REV / name).read_text()).items():
            for m, sel in block.items():
                for lr, v in sel['candidates'].items():
                    out[(ds, m, float(lr))] = v
    alias = {'fedavg': 'fedavg', 'fixed_topk_ef': 'fixed10', 'scheduled_topk_ef': 'scheduled_topk_ef'}
    for sub in ('gray/tune', 'tune'):
        for r in json.loads((SS / sub / 'index.json').read_text()):
            j = r['job']
            if j['method'] in alias and r.get('selection_score') is not None:
                out[(j['dataset'], alias[j['method']], j['lr'])] = r['selection_score']
    return out


def selected():
    sel = {}
    rev = json.loads((REV / 'selection.json').read_text())['selected']
    for name in ('addendum_selection.json', 'addendum8_selection.json'):
        for ds, block in json.loads((REV / name).read_text()).items():
            for m, s in block.items():
                sel[(ds, m)] = s['lr']
    for ds in DS:
        for m in REVISION:
            sel[(ds, m)] = rev[ds][m]['lr'] if isinstance(rev[ds][m], dict) else rev[ds][m]
    for sub, names in (('gray', ('mnist', 'fmnist')), ('', ('cifar10', 'cifar100'))):
        s = json.loads(((SS / sub) / 'selection.json').read_text())['selected']
        for ds in names:
            for m, key in (('fedavg', 'fedavg'), ('fixed10', 'fixed_topk_ef'), ('scheduled_topk_ef', 'scheduled_topk_ef')):
                sel[(ds, m)] = s[ds][key]['lr']
    return sel


def main():
    if MODE == 'v8':
        jobs = [make(ds, m, UP[ds]) for ds in DS for m in STACKED + REVISION + OLD_ORIGINAL]
        sel = selected()
        jobs += [make(ds, m, sel[(ds, m)]) for ds, m in CALIBRATE]
        rows = rr.execute('addendum_ratecheck', jobs, DATA, WORKERS)
    elif MODE == 'v9':
        jobs = [make(ds, m, UP[ds]) for ds in DS for m in EIGHT]
        rows = rr.execute('addendum8_ratecheck', jobs, DATA, WORKERS)
    else:
        raise SystemExit(__doc__)
    for r in rows:
        j = r['job']
        print(j['dataset'], j.get('combo') or j['variant'], j['lr'], r['status'], r.get('validation_score'), flush=True)


if __name__ == '__main__':
    main()
