"""Require exact replay except the three explicitly recorded single-count cases."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def assess_verification(record):
    rows=record['models'];assert len(rows)==373 and len({r['identity'] for r in rows})==373
    assert sum(not r['validation_only'] for r in rows)==239 and sum(r['validation_only'] for r in rows)==134
    ledger=json.loads((ROOT/'strengthened_build/replay_exceptions.json').read_text())
    assert ledger['source_sha256']==hashlib.sha256((ROOT/'experiments/fl_strengthened_v6.py').read_bytes()).hexdigest()
    assert len(ledger['cases'])==3
    expected={r['identity']:r for r in ledger['cases']};observed=[]
    for r in rows:
        assert r['personalized_holdout_accuracy']==r['recorded_personalized_holdout_accuracy']
        assert r['final_model_tensors_finite'] and r['per_event_work_and_payload_totals_match']
        assert r['partition_complete_and_disjoint'] and r['dataset_content_hash_matches']
        changes=[]
        if r['test_accuracy']!=r['recorded_test_accuracy']:
            n=r['official_test_examples'];changes.append({'scope':'official_test','n':n,'recorded_correct':round(r['recorded_test_accuracy']*n),'replayed_correct':round(r['test_accuracy']*n)})
        for i,(a,b,n) in enumerate(zip(r['client_holdout_accuracy'],r['recorded_client_holdout_accuracy'],r['holdout_sizes'])):
            if a!=b:changes.append({'scope':'client_holdout','client':i,'n':n,'recorded_correct':round(b*n),'replayed_correct':round(a*n)})
        if changes:
            assert not r['validation_only'] and r['status']=='evaluation_mismatch' and r['identity'] in expected
            e=expected[r['identity']];assert r['model_sha256']==e['model_sha256'] and changes==e['changes']
            assert len(changes)==1 and abs(changes[0]['recorded_correct']-changes[0]['replayed_correct'])==1
            observed.append(e)
        else:assert r['status']=='passed'
    assert {r['identity'] for r in observed}==set(expected)
    assert sum(c['changes'][0]['scope']=='official_test' for c in observed)==1
    return sorted(observed,key=lambda r:r['identity'])
def require_verified_evidence(record):
    disclosures=assess_verification(record)
    assert record['status']=='passed_with_disclosed_replay_differences'
    assert record['disclosures']==disclosures
    return disclosures
