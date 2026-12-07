"""8-bit comparison with runner v9 (= frozen v8 + int8 codec, built by build_runner_v9.py).

Variants (FedAvg local training and sample-weighted aggregation, as FedQuarter):
  int8_2way : int8 in both directions; the downlink sends the error-compensated change of the server
              model against a reference that every client tracks; stochastic int8 uplink;
              full schedule (32 steps, T rounds)                      -> about 25% of FedAvg's traffic
  int8up_64 : FP16 model downlink (stateless, as in FedQuarter) and stochastic int8 uplink;
              64 local steps, T/2 rounds                               -> about 19% of FedAvg's traffic
Protocol as in stacking.py: rates chosen on client holdouts with tuning seed 1001 over 20 periods
(ties favour the smaller rate; no test data), then seeds 52-56. The scale stage repeats the
100-client, 10%-participation check for int8up_64 (int8_2way needs full participation).

Usage: python stacking8.py {tune|main} DATASET [DATASET ...]  |  python stacking8.py scale
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_addendum  # noqa: F401  (installs the override-aware argument builder)
import run_revision as rr  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'major_revision' / 'experiments'))
import fl_review_v9  # noqa: E402
rr.fl = fl_review_v9   # module level, so spawned workers use v9 as well

REV = Path(__file__).resolve().parents[1] / 'major_revision'
DATA = Path(os.environ.get('DATA_DIR', str(Path(__file__).resolve().parents[1] / 'datasets')))
GRID = {'mnist': [.01, .03, .1], 'fmnist': [.01, .03, .1], 'cifar10': [.03, .1, .3], 'cifar100': [.03, .1, .3]}
SEEDS = [52, 53, 54, 55, 56]
WORKERS = int(os.environ.get('WORKERS', '2'))
COMBOS = ['int8_2way', 'int8up_64']


def make(ds, combo, lr, seed, periods, **extra):
    if combo == 'int8_2way':
        base = dict(variant='fedavg', rounds=periods, local_steps=32, overrides={'wire_precision': 'int8'})
    elif combo == 'int8up_64':
        base = dict(variant='fedavg', rounds=periods // 2, local_steps=64,
                    overrides={'wire_precision': 'float16', 'uplink_int8': True})
    else:
        raise ValueError(combo)
    return dict(dataset=ds, combo=combo, lr=lr, seed=seed, **base, **extra)


def main():
    stage, datasets = sys.argv[1], sys.argv[2:]
    path = REV / 'addendum8_selection.json'
    if stage == 'tune':
        jobs = [make(ds, c, lr, 1001, 20, validation_only=True, eval_every=5)
                for ds in datasets for c in COMBOS for lr in GRID[ds]]
        rows = rr.execute('addendum8_tune_' + '_'.join(datasets), jobs, DATA, WORKERS)
        selection = json.loads(path.read_text()) if path.exists() else {}
        for ds in datasets:
            selection.setdefault(ds, {})
            for c in COMBOS:
                valid = [r for r in rows if r['job']['dataset'] == ds and r['job']['combo'] == c and r['status'] == 'completed']
                best = sorted(valid, key=lambda r: (-r['validation_score'], r['job']['lr']))[0]
                selection[ds][c] = {'lr': best['job']['lr'], 'validation_score': best['validation_score'],
                                    'candidates': {str(r['job']['lr']): r['validation_score'] for r in valid},
                                    'identity': best['identity']}
        rr.write(path, selection)
        print(json.dumps(selection, indent=1))
    elif stage == 'main':
        selection = json.loads(path.read_text())
        jobs = [make(ds, c, selection[ds][c]['lr'], s, 50 if 'mnist' in ds else 100)
                for ds in datasets for c in COMBOS for s in SEEDS]
        rows = rr.execute('addendum8_main_' + '_'.join(datasets), jobs, DATA, WORKERS)
        for r in rows:
            print(r['job']['dataset'], r['job']['combo'], r['job']['seed'], r['status'], r.get('test_accuracy'), r.get('total_application_bytes'))
    elif stage == 'scale':
        lr = json.loads((REV / 'scale_selection.json').read_text())
        lr = lr['lr'] if isinstance(lr, dict) and 'lr' in lr else 0.1
        assert lr == 0.1
        jobs = [dict(make('cifar100', 'int8up_64', lr, s, 100), model='wide_mlp', num_clients=100, participation=0.1,
                     calibration='first_active', eval_every=5) for s in (92, 93, 94)]
        rows = rr.execute('addendum8_scale', jobs, DATA, WORKERS)
        for r in rows:
            print(r['job']['seed'], r['status'], r.get('test_accuracy'), r.get('total_application_bytes'))
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    main()
