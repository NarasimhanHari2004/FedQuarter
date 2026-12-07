"""Rate sensitivity on the grayscale tasks: the key configurations rerun at rate 0.3.

The rate check (ratecheck.py) found that one step above the grid, 0.3 instead of 0.1, raised the
client-holdout score of every checked configuration on MNIST and Fashion-MNIST. This stage repeats
the main protocol (seeds 52-56, 50 periods, test accuracy at matched two-way budgets) at 0.3 for
the configurations behind the paper's claims: FedQuarter, FedQuarter-8, the stateful 8-bit scheme,
the three ablations, FedAvg, and the two strongest baselines there (Matched-EF, Fixed-10-EF).
Jobs are identical to the main-run jobs of each configuration except for the rate.

Stages: addendum_rate03 (frozen v8 runner) and addendum8_rate03 (v9, 8-bit configurations only).

Usage: python rate03.py v8 | v9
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
DATA = Path(os.environ.get('DATA_DIR', str(Path(__file__).resolve().parents[1] / 'datasets')))
WORKERS = int(os.environ.get('WORKERS', '2'))
DS = ['mnist', 'fmnist']
LR = 0.3
SEEDS = [52, 53, 54, 55, 56]
RET = json.loads((REV / 'matched_retention.json').read_text())
V8 = ['fp16_64', 'matched_fp16', 'fp16', 'less_frequent', 'fixed_matched', 'fixed10', 'fedavg']
V9 = ['int8up_64', 'int8_2way']


def make(ds, m, seed):
    if m in ('fp16_64', 'matched_fp16'):
        return stacking.make(ds, m, LR, seed, 50)
    if m in V9:
        import stacking8
        return stacking8.make(ds, m, LR, seed, 50)
    if m in ('fp16', 'less_frequent', 'fixed_matched'):
        return rr.job(ds, m, LR, seed, 50, retention=RET[ds])     # as in major_revision/main
    return rr.job(ds, m, LR, seed, 50)                            # fixed10 as in major_revision/main, fedavg as in addendum_fedavg_seeds


def main():
    if MODE == 'v8':
        rows = rr.execute('addendum_rate03', [make(ds, m, s) for ds in DS for m in V8 for s in SEEDS], DATA, WORKERS)
    elif MODE == 'v9':
        rows = rr.execute('addendum8_rate03', [make(ds, m, s) for ds in DS for m in V9 for s in SEEDS], DATA, WORKERS)
    else:
        raise SystemExit(__doc__)
    for r in rows:
        j = r['job']
        print(j['dataset'], j.get('combo') or j['variant'], j['seed'], r['status'], r.get('test_accuracy'), r.get('total_application_bytes'), flush=True)


if __name__ == '__main__':
    main()
