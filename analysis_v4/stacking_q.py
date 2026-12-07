"""Two controls for the 25% budget, run with the existing runners (no runner changes).

Variants
  quarter : FedAvg with 32-bit exchanges, 4E = 128 local steps, and a quarter of the rounds
            (floor(T/4): 12 on MNIST and Fashion-MNIST, 25 on CIFAR-10/100). Frozen v8 runner.
            Its schedule ends within the 25% budget, like FedQuarter's, with the same local computation
            up to the rounding of T/4 (1,536 of 1,600 local steps on the grayscale tasks).
  fedpaq  : FedPAQ-style periodic averaging with quantized uploads: the stochastic 8-bit uplink of runner v9
            (blocks of 512 values, one float32 scale), a 32-bit downlink, and FedQuarter's schedule
            (2E = 64 local steps, T/2 rounds). It differs from FedQuarter-8 only in the 32-bit downlink.

Protocol as in stacking.py: learning rate chosen on client holdouts (tuning seed 1001, 20 periods,
size-weighted holdout accuracy, ties favour the smaller rate; no test data), then the main seeds:
52-56 for quarter (an ablation, like the other ablations) and 52-54 for fedpaq (a baseline, like most baselines).

Usage: python stacking_q.py q|p tune DATASET...      -> stage addendum{q,p}_tune, selection addendum{q,p}_selection.json
       python stacking_q.py q|p main DATASET         -> stage addendum{q,p}_main_DATASET
       python stacking_q.py q ratecheck              -> tuning protocol one and two steps above the grid (as ratecheck.py, ratecheck_b.py)
       python stacking_q.py q rate03                 -> grayscale main runs at 0.3 (as rate03.py)
       python stacking_q.py q scale                  -> 100-client, 10%-participation check (as the other scale runs)
"""
import json
import os
import sys
from pathlib import Path

KIND = sys.argv[1] if len(sys.argv) > 1 else ''
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_addendum  # noqa: F401,E402  (installs the override-aware argument builder)
import run_revision as rr  # noqa: E402
if KIND == 'p':   # module level, so the spawned workers (which re-import this file with the same argv) use v9 too
    import stacking8  # noqa: E402,F401  (sets rr.fl = fl_review_v9)

REV = Path(__file__).resolve().parents[1] / 'major_revision'
DATA = Path(os.environ.get('DATA_DIR', str(Path(__file__).resolve().parents[1] / 'datasets')))
WORKERS = int(os.environ.get('WORKERS', '2'))
GRID = {'mnist': [.01, .03, .1], 'fmnist': [.01, .03, .1], 'cifar10': [.03, .1, .3], 'cifar100': [.03, .1, .3]}
UP = {'mnist': [0.3, 1.0], 'fmnist': [0.3, 1.0], 'cifar10': [1.0], 'cifar100': [1.0]}   # one and two steps above each grid
SEEDS = {'q': [52, 53, 54, 55, 56], 'p': [52, 53, 54]}
COMBO = {'q': 'quarter', 'p': 'fedpaq'}


def make(ds, combo, lr, seed, periods, **extra):
    if combo == 'quarter':
        base = dict(variant='fedavg', rounds=periods // 4, local_steps=128, overrides={'wire_precision': 'float32'})
    elif combo == 'fedpaq':
        base = dict(variant='fedavg', rounds=periods // 2, local_steps=64,
                    overrides={'wire_precision': 'float32', 'uplink_int8': True})
    else:
        raise ValueError(combo)
    return dict(dataset=ds, combo=combo, lr=lr, seed=seed, **base, **extra)


def tune_kw():
    return dict(validation_only=True, eval_every=5)


def report(rows):
    for r in rows:
        j = r['job']
        print(j['dataset'], j['combo'], j['lr'], j['seed'], r['status'], r.get('test_accuracy'), r.get('validation_score'),
              r.get('total_application_bytes'), round(r.get('training_elapsed_seconds') or 0), flush=True)


def main():
    if KIND not in COMBO or len(sys.argv) < 3:
        raise SystemExit(__doc__)
    stage, args, combo = sys.argv[2], sys.argv[3:], COMBO[KIND]
    path = REV / f'addendum{KIND}_selection.json'
    if stage == 'tune':
        jobs = [make(ds, combo, lr, 1001, 20, **tune_kw()) for ds in args for lr in GRID[ds]]
        rows = rr.execute(f'addendum{KIND}_tune', jobs, DATA, WORKERS)
        selection = json.loads(path.read_text()) if path.exists() else {}
        for ds in args:
            valid = [r for r in rows if r['job']['dataset'] == ds and r['status'] == 'completed']
            best = sorted(valid, key=lambda r: (-r['validation_score'], r['job']['lr']))[0]
            selection.setdefault(ds, {})[combo] = {
                'lr': best['job']['lr'], 'validation_score': best['validation_score'],
                'candidates': {str(r['job']['lr']): r['validation_score'] for r in valid}, 'identity': best['identity']}
        rr.write(path, selection)
        print(json.dumps(selection, indent=1))
    elif stage == 'main':
        selection = json.loads(path.read_text())
        (ds,) = args
        jobs = [make(ds, combo, selection[ds][combo]['lr'], s, 50 if 'mnist' in ds else 100) for s in SEEDS[KIND]]
        report(rr.execute(f'addendum{KIND}_main_{ds}', jobs, DATA, WORKERS))
    elif stage == 'ratecheck' and KIND == 'q':
        jobs = [make(ds, combo, lr, 1001, 20, **tune_kw()) for ds in GRID for lr in UP[ds]]
        report(rr.execute('addendumq_ratecheck', jobs, DATA, WORKERS))
    elif stage == 'rate03' and KIND == 'q':
        jobs = [make(ds, combo, 0.3, s, 50) for ds in ('mnist', 'fmnist') for s in SEEDS['q']]
        report(rr.execute('addendumq_rate03', jobs, DATA, WORKERS))
    elif stage == 'scale' and KIND == 'q':
        lr = json.loads((REV / 'scale_selection.json').read_text())
        lr = lr['lr'] if isinstance(lr, dict) and 'lr' in lr else 0.1
        assert lr == 0.1
        jobs = [dict(make('cifar100', combo, lr, s, 100), model='wide_mlp', num_clients=100, participation=0.1,
                     calibration='first_active', eval_every=5) for s in (92, 93, 94)]
        report(rr.execute('addendumq_scale', jobs, DATA, WORKERS))
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
