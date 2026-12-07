"""Print the quick-start runs: final test accuracy and two-way traffic.

Usage: python quickstart/summary.py [STAGE]   (default: quickstart_mnist)
"""
import json
import sys
from pathlib import Path

stage = sys.argv[1] if len(sys.argv) > 1 else 'quickstart_mnist'
index = Path(__file__).resolve().parents[1] / 'major_revision' / stage / 'index.json'
rows = json.loads(index.read_text())


def name(job):
    if job.get('overrides', {}).get('wire_precision') == 'float16' and job.get('local_steps') == 64:
        return 'FedQuarter'
    return 'FedAvg' if job.get('variant') == 'fedavg' else job.get('variant', '?')


done = [r for r in rows if r.get('status') == 'completed']
ref = next((r['total_application_bytes'] for r in done if name(r['job']) == 'FedAvg'), None)
print(f"{'Method':<12}{'Rounds':>8}{'Test accuracy':>16}{'Two-way traffic':>18}{'vs FedAvg':>11}")
for r in rows:
    if r.get('status') != 'completed':
        print(f"{name(r['job']):<12}  {r.get('status')}")
        continue
    mib = r['total_application_bytes'] / 2 ** 20
    share = f"{r['total_application_bytes'] / ref:.1%}" if ref else '-'
    print(f"{name(r['job']):<12}{r['job']['rounds']:>8}{100 * r['test_accuracy']:>15.2f}%{mib:>14.1f} MiB{share:>11}")
