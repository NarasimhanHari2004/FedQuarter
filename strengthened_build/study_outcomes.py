"""Account for every planned benchmark, including the two retained failures."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
ATTEMPTS={'main':66,'gray/main':66,'stress/main':100,'architecture/main':9}
COMPLETIONS={'main':66,'gray/main':66,'stress/main':100,'architecture/main':7}
TOTAL_ATTEMPTS=sum(ATTEMPTS.values())
TOTAL_COMPLETIONS=sum(COMPLETIONS.values())
def job_key(job):return json.dumps(job,sort_keys=True,separators=(',',':'))
def retained_failures():
    r=json.loads((ROOT/'strengthened_build/benchmark_failures.json').read_text())
    assert r['source_sha256']==hashlib.sha256((ROOT/'experiments/fl_strengthened_v6.py').read_bytes()).hexdigest()
    failures=r['failures'];assert len(failures)==2
    assert {(f['stage'],f['job']['method'],f['job']['seed'],f['job']['lr']) for f in failures}=={
      ('architecture/main','proposed',54,.3),('architecture/main','gap_sample',54,.3)}
    for f in failures:
        assert f['error']=="FloatingPointError('Nonfinite local loss.')"
        assert f['status']=='numerical_failure' and f['reported_accuracy'] is None
        assert hashlib.sha256((ROOT/f['console_file']).read_bytes()).hexdigest()==f['console_sha256']
    return failures
def allowed_failure(stage,record):
    return any(f['stage']==stage and f['job']==record['job'] and f['error']==record.get('error') for f in retained_failures())
def stage_complete(stage):
    root=ROOT/'strengthened_study'/stage
    if not (root/'index.json').exists():return False
    records=json.loads((root/'index.json').read_text())
    keys=[job_key(r['job']) for r in records]
    assert len(set(keys))==len(keys),'Duplicate benchmark outcome'
    failed=[r for r in records if 'error' in r]
    for r in failed:assert allowed_failure(stage,r),('Unexpected benchmark failure',stage,r)
    if len(records)!=ATTEMPTS[stage]:return False
    jobs=json.loads((root/'jobs.json').read_text())
    assert set(keys)=={job_key(j) for j in jobs}
    assert len(failed)==ATTEMPTS[stage]-COMPLETIONS[stage]
    return len(list(root.glob('runs/*/result.json')))==COMPLETIONS[stage]
def require_complete():
    for stage in ATTEMPTS:assert stage_complete(stage),stage
    return retained_failures()
