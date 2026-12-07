"""Audit packet ledgers and replay saved final models for runs not yet in the authors'
verification ledger (major_revision/verification/models.json). Adapted from
major_revision/verify_models.py; also handles sparse uplinks with a float16 downlink.

Usage: python verify_new_models.py DATA_DIR STAGE [STAGE ...]   (writes verification/models_addendum.json)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REV = Path(__file__).resolve().parents[1] / 'major_revision'
sys.path.insert(0, str(REV / 'experiments'))
import fl_review_v8 as fl  # noqa: E402
import fl_review_v9 as fl9  # noqa: E402  (v8 + int8 codec; used only for runs it produced)
RUNNERS = {hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest(): mod for mod in (fl, fl9)}


AVAILABLE = {'mnist': 'MNIST/raw', 'fmnist': 'FashionMNIST/raw', 'cifar10': 'cifar-10-batches-py', 'cifar100': 'cifar-100-python'}


def read(p):
    return json.loads(Path(p).read_text())


def audit(m, r, h):
    dim = m['parameter_count']; c = m['config']
    up = r['setup']['upload_bytes']; down = r['setup']['download_bytes']
    if c['method'] == 'proposed':
        n = len(r['setup']['clients']); assert up == 32 * n and down == (24 + 4 * dim + 8) * n
    for e in h:
        assert e['upload_bytes'] == sum(x['upload_bytes'] for x in e['clients'])
        assert e['download_bytes'] == sum(x['download_bytes'] for x in e['clients'])
        for x in e['clients']:
            q = x['selected_coordinates']; u = x['upload_bytes']; d = x['download_bytes']
            i8 = 24 + 4 * ((dim + c.get('int8_bucket', 512) - 1) // c.get('int8_bucket', 512)) + dim
            if c.get('wire_precision') == 'int8':
                assert d == i8 and u == i8, (d, u, i8)
                continue
            if c.get('uplink_int8'):   # FedQuarter-8 (FP16 downlink) or FedPAQ (32-bit downlink)
                assert d == (24 + 2 * dim if c['wire_precision'] == 'float16' else 24 + 4 * dim) and u == i8, (d, u, i8)
                continue
            if c['method'] == 'feddst' and c['cached_masks']:
                assert u in [24 + 4 * q, 24 + 4 * q + (dim + 7) // 8]
                assert d in [24 + 4 * q, 24 + 4 * q + (dim + 7) // 8]
                continue
            assert d == (24 + 2 * dim if c['wire_precision'] == 'float16' else 24 + 4 * dim)
            if c['method'] in ['fedavg', 'fedprox']:
                assert u == (24 + 2 * dim if c['wire_precision'] == 'float16' else 24 + 4 * dim)
            else:
                assert u == (32 if c['method'] == 'proposed' else 24) + 8 * q, (u, q, c['method'])
        up += e['upload_bytes']; down += e['download_bytes']
    assert up + down == r['total_application_bytes']
    return {'upload_bytes': up, 'download_bytes': down, 'total': up + down}


def main():
    data = Path(sys.argv[1]).resolve(); stages = sys.argv[2:]
    known = {r['identity'] for r in read(REV / 'verification/models.json')}
    out = REV / 'verification/models_addendum.json'
    report = read(out) if out.exists() else []
    done = {r['identity'] for r in report}
    cache = {}; torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    for stage in stages:
        for r in read(REV / stage / 'index.json'):
            if r['status'] != 'completed' or r['identity'] in known or r['identity'] in done:
                continue
            folder = next((REV / stage / 'runs').glob('*_' + r['identity'][:16]))
            m = read(folder / 'manifest.json'); h = read(folder / 'rounds.json'); c = m['config']
            if not (data / AVAILABLE[c['dataset']]).exists():   # replay only datasets present on this machine
                continue
            runner = RUNNERS[m['source_sha256']]   # the exact runner source that produced the run
            assert len(h) == c['comm_rounds']
            ledger = audit(m, r, h)
            args = runner.parser().parse_args(['--method', c['method']])
            for k, v in c.items():
                setattr(args, k, v)
            args.data_dir = str(data)
            if c['dataset'] not in cache:
                cache[c['dataset']] = fl.load_data(args)
            train, heldout, test, nc, ch, sz = cache[c['dataset']]
            model = runner.get_model(c["model"], nc, ch, sz)
            with np.load(folder / 'final_model.npz', allow_pickle=False) as saved:
                assert str(saved['identity']) == r['identity']
                vector = torch.from_numpy(saved['global_vector'].copy())
            row = {'stage': stage, 'identity': r['identity'], 'job': r['job'], 'ledger': ledger,
                   'model_sha256': hashlib.sha256((folder / 'final_model.npz').read_bytes()).hexdigest()}
            if c['validation_only']:
                scores = [runner.evaluate(model, vector, runner.Subset(heldout, ids)) if ids else None for ids in m['holdout_indices']]
                sizes = list(map(len, m['holdout_indices']))
                diffs = [round((x - y) * n) for x, y, n in zip(scores, r['client_holdout_accuracy'], sizes) if n]
                row.update(kind='validation_holdout', correct_count_differences=diffs, exact=all(v == 0 for v in diffs))
            else:
                actual = runner.evaluate(model, vector, test); diff = round((actual - r['test_accuracy']) * len(test))
                row.update(kind='test', recorded_accuracy=r['test_accuracy'], replayed_accuracy=actual,
                           correct_count_difference=diff, exact=diff == 0)
            report.append(row); done.add(r['identity']); fl.atomic_save(out, report)
            print(json.dumps({'stage': stage, 'job': r['job'], 'exact': row['exact']}), flush=True)
    print(json.dumps({'verified': len(report), 'exact': sum(x['exact'] for x in report)}), flush=True)


if __name__ == '__main__':
    main()
