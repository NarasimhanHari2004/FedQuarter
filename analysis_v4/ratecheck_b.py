"""Second step of the rate check, grayscale tasks only: rate 1.0, one step above 0.3.

ratecheck.py found that 0.3 beats the selected 0.1 on client holdouts for every checked configuration
on MNIST and Fashion-MNIST. This step tries 1.0 with the same protocol and configurations, so that
the paper can say whether 0.3 is the best rate of the extended grid {0.01, 0.03, 0.1, 0.3, 1.0}.

Stages: addendum_ratecheck_b (frozen v8 runner) and addendum8_ratecheck_b (v9, 8-bit configurations).

Usage: python ratecheck_b.py v8b | v9b
"""
import sys

MODE = sys.argv[1] if len(sys.argv) > 1 else ''
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ratecheck as rc  # noqa: E402  (its own MODE is not 'v9', so it leaves the runner alone)
if MODE == 'v9b':   # module level, so the spawned workers use v9 too
    import stacking8  # noqa: E402,F401  (sets rr.fl = fl_review_v9)

GRAY = ['mnist', 'fmnist']
UP2 = 1.0


def main():
    if MODE == 'v8b':
        jobs = [rc.make(ds, m, UP2) for ds in GRAY for m in rc.STACKED + rc.REVISION + rc.OLD_ORIGINAL]
        rows = rc.rr.execute('addendum_ratecheck_b', jobs, rc.DATA, rc.WORKERS)
    elif MODE == 'v9b':
        jobs = [rc.make(ds, m, UP2) for ds in GRAY for m in rc.EIGHT]
        rows = rc.rr.execute('addendum8_ratecheck_b', jobs, rc.DATA, rc.WORKERS)
    else:
        raise SystemExit(__doc__)
    for r in rows:
        j = r['job']
        print(j['dataset'], j.get('combo') or j['variant'], j['lr'], r['status'], r.get('validation_score'), flush=True)


if __name__ == '__main__':
    main()
