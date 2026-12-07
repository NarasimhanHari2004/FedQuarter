"""Post hoc stacking check with the frozen v8 runner (no runner changes).

Variants
  fp16_64      : FedAvg, float16 packets in both directions, 64 local steps, half the rounds
  matched_fp16 : Fixed-K with error feedback at the revision's matched retention,
                 float16 dense downlink, float32 values + uint32 indices on the sparse uplink

Protocol (same as the revision): learning rate chosen on client holdouts with tuning
seed 1001 over a 20-period horizon (10 rounds for the 64-step variant), largest
size-weighted holdout score wins, ties favour the smaller rate; no test data are used.
Main runs: seeds 52-56, 50 periods (grayscale) or 100 periods (CIFAR).

Usage: python stacking.py {tune|main} DATASET [DATASET ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_addendum  # noqa: F401  (installs the override-aware argument builder)
import run_revision as rr  # noqa: E402

REV = Path(__file__).resolve().parents[1] / 'major_revision'
DATA = Path(str(Path(__file__).resolve().parents[1] / 'datasets'))
RET = json.loads((REV / 'matched_retention.json').read_text())
GRID = {'mnist': [.01, .03, .1], 'fmnist': [.01, .03, .1], 'cifar10': [.03, .1, .3], 'cifar100': [.03, .1, .3]}
SEEDS = [52, 53, 54, 55, 56]
import os
WORKERS = int(os.environ.get('WORKERS', '2'))


def make(ds, combo, lr, seed, periods, **extra):
    if combo == 'fp16_64':
        base = dict(variant='less_frequent', rounds=periods // 2, local_steps=64,
                    overrides={'wire_precision': 'float16'})
    elif combo == 'matched_fp16':
        base = dict(variant='fixed_matched', rounds=periods, local_steps=32,
                    overrides={'wire_precision': 'float16'})
    else:
        raise ValueError(combo)
    return dict(dataset=ds, combo=combo, lr=lr, seed=seed, retention=RET[ds], **base, **extra)


def main():
    stage, datasets = sys.argv[1], sys.argv[2:]
    combos = ['fp16_64', 'matched_fp16']
    if stage == 'tune':
        jobs = [make(ds, c, lr, 1001, 20, validation_only=True, eval_every=5)
                for ds in datasets for c in combos for lr in GRID[ds]]
        rows = rr.execute('addendum_tune_' + '_'.join(datasets), jobs, DATA, WORKERS)
        path = REV / 'addendum_selection.json'
        selection = json.loads(path.read_text()) if path.exists() else {}
        for ds in datasets:
            selection.setdefault(ds, {})
            for c in combos:
                valid = [r for r in rows if r['job']['dataset'] == ds and r['job']['combo'] == c and r['status'] == 'completed']
                best = sorted(valid, key=lambda r: (-r['validation_score'], r['job']['lr']))[0]
                selection[ds][c] = {'lr': best['job']['lr'], 'validation_score': best['validation_score'],
                                    'candidates': {str(r['job']['lr']): r['validation_score'] for r in valid},
                                    'identity': best['identity']}
        rr.write(path, selection)
        print(json.dumps(selection, indent=1))
    elif stage == 'main':
        selection = json.loads((REV / 'addendum_selection.json').read_text())
        jobs = [make(ds, c, selection[ds][c]['lr'], s, 50 if 'mnist' in ds else 100)
                for ds in datasets for c in combos for s in SEEDS]
        rows = rr.execute('addendum_main_' + '_'.join(datasets), jobs, DATA, WORKERS)
        for r in rows:
            print(r['job']['dataset'], r['job']['combo'], r['job']['seed'], r['status'], r.get('test_accuracy'),
                  r.get('total_application_bytes'))
    else:
        raise ValueError(stage)


if __name__ == '__main__':
    main()
