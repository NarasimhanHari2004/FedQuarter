"""Rate check for the scale setting (CIFAR-100, 4.3M-parameter MLP, 100 clients, 10% participation).

The scale protocol shares one rate across methods: the best of {0.01, 0.03, 0.1} for Fixed-10-EF on client
holdouts (major_revision/scale_tune), which was 0.1, the top of that grid. This stage repeats that tuning
job one step higher, at 0.3, with the frozen v8 runner (job identical to scale_tune's except for the rate).

Usage: python ratecheck_scale.py
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'major_revision' / 'experiments'))
import run_addendum  # noqa: F401,E402
import run_revision as rr  # noqa: E402

WORK = Path(__file__).resolve().parents[1]
REV = WORK / 'major_revision'
DATA = Path(os.environ.get('DATA_DIR', str(Path(__file__).resolve().parents[1] / 'datasets')))


def main():
    job = rr.job('cifar100', 'fixed10', 0.3, 1001, 20, model='wide_mlp', num_clients=100, participation=.1, validation_only=True, eval_every=5)
    old = json.loads((REV / 'scale_tune' / 'jobs.json').read_text())
    assert any(dict(j, lr=None) == dict(job, lr=None) for j in old)
    rows = rr.execute('addendum_scale_ratecheck', [job], DATA, 1)
    stored = {r['job']['lr']: r['validation_score'] for r in json.loads((REV / 'scale_tune' / 'index.json').read_text())}
    for r in rows:
        print('scale Fixed-10-EF', r['job']['lr'], r['status'], r.get('validation_score'), 'stored:', stored, flush=True)


if __name__ == '__main__':
    main()
