"""Launch extra stages with the frozen v8 runner, without touching the frozen revision stages.

Usage: python run_addendum.py STAGE JOBS.json DATA_DIR WORKERS

A job may carry "overrides": {argparse_field: value}; they are applied after the
revision's own argument builder (run_revision.arguments), e.g.
{"method": "fixed_topk_ef", "k0": 0.0645, "wire_precision": "float16"}.
"""
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1] / 'major_revision' / 'experiments'
sys.path.insert(0, str(EXP))
import run_revision as rr  # noqa: E402

_original_arguments = rr.arguments


def arguments(job, data, output):
    job = dict(job)
    overrides = job.pop('overrides', {})
    namespace = _original_arguments(job, data, output)
    for key, value in overrides.items():
        if not hasattr(namespace, key):
            raise KeyError(f'Unknown runner argument: {key}')
        setattr(namespace, key, value)
    return namespace


rr.arguments = arguments

if __name__ == '__main__':
    stage, jobs_path, data, workers = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]).resolve(), int(sys.argv[4])
    jobs = json.loads(jobs_path.read_text())
    rows = rr.execute(stage, jobs, data, workers)
    summary = [{'job': r['job'], 'status': r['status'], 'test_accuracy': r.get('test_accuracy'),
                'total_application_bytes': r.get('total_application_bytes'),
                'seconds': r.get('training_elapsed_seconds')} for r in rows]
    print(json.dumps(summary, indent=1))
