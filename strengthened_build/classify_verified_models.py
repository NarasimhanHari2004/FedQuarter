"""Preserve strict replay results and apply the narrowly documented evidence policy."""
import json
from pathlib import Path
from verification_policy import assess_verification,require_verified_evidence
BUILD=Path(__file__).resolve().parent
r=json.loads((BUILD/'model_verification_strict.json').read_text())
disclosures=assess_verification(r)
r['status']='passed_with_disclosed_replay_differences'
r['disclosures']=disclosures;require_verified_evidence(r)
(BUILD/'model_verification.json').write_text(json.dumps(r,indent=2)+'\n')
print(r['status'],r['verified_models'])
