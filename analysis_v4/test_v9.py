"""Tests for fl_review_v9.py (int8 extension of the frozen v8 runner).

1. Codec: packet length, deterministic error <= scale/2, stochastic rounding unbiased and < scale,
   seeded determinism, non-finite input rejected.
2. Equivalence: short MNIST runs of five existing configurations under v8 and v9 give identical per-round
   packet lengths, test accuracies, and holdout accuracies.
3. int8 runs: packet lengths follow 24 + 4*ceil(d/bucket) + d, and an interrupted two-way int8 run
   resumed from its checkpoint matches an uninterrupted one exactly.
Usage: python -I test_v9.py DATA_DIR
"""
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1] / 'major_revision' / 'experiments'
sys.path.insert(0, str(EXP))
DATA = Path(sys.argv[1])


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, EXP / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v8 = load('fl_review_v8', 'fl_review_v8.py')
v9 = load('fl_review_v9', 'fl_review_v9.py')
import run_revision as rr  # noqa: E402  (its own import of fl_review_v8 is replaced below as needed)

# ---------------------------------------------------------------- 1. codec
g = torch.Generator().manual_seed(0)
for dim, bucket in [(1, 512), (511, 512), (512, 512), (269322, 512), (83126, 512), (1000, 7)]:
    x = torch.randn(dim, generator=g) * torch.logspace(-4, 0, dim) ** 0.5
    for stochastic in (False, True):
        gen = torch.Generator().manual_seed(123) if stochastic else None
        p = v9.encode_int8(x, bucket, gen)
        blocks = (dim + bucket - 1) // bucket
        assert len(p) == 24 + 4 * blocks + dim
        y, _ = v9.decode_exchange(p, 'cpu')
        scale = torch.zeros(blocks * bucket); scale[:dim] = x.abs()
        scale = (scale.view(blocks, bucket).amax(1) / 127).repeat_interleave(bucket)[:dim]
        err = (y - x).abs()
        bound = scale * (0.5 if not stochastic else 1.0) * (1 + 1e-5) + 1e-12
        assert bool((err <= bound).all()), (dim, bucket, stochastic, float((err - bound).max()))
        if stochastic:
            again = v9.encode_int8(x, bucket, torch.Generator().manual_seed(123))
            assert again == p
x = torch.full((4096,), 0.3) * torch.linspace(-1, 1, 4096)
draws = torch.stack([v9.decode_exchange(v9.encode_int8(x, 512, torch.Generator().manual_seed(s)), 'cpu')[0] for s in range(400)])
bias = (draws.mean(0) - x).abs().max() / (x.abs().max() / 127)
assert bias < 0.25, float(bias)  # mean error well below one quantization step after 400 draws
try:
    v9.encode_int8(torch.tensor([1.0, float('nan')]), 512)
    raise AssertionError('nonfinite accepted')
except FloatingPointError:
    pass
print('codec: ok (lengths, error bounds, determinism, unbiasedness, nonfinite rejection)')


# ---------------------------------------------------------------- 2. v8 == v9 on shared paths
def args_for(mod, job, out, **set_):
    rr.fl = mod
    ns = rr.arguments(job, DATA, out)
    for k, v in set_.items():
        setattr(ns, k, v)
    return ns


def rounds_of(result):
    return json.loads((Path(result['directory']) / 'rounds.json').read_text())


def strip(h):
    keep = ('round', 'test_accuracy', 'client_holdout_accuracy', 'upload_bytes', 'download_bytes', 'learning_rate')
    return [{**{k: e[k] for k in keep}, 'clients': [(c['upload_bytes'], c['download_bytes'], c['local_steps'],
                                                       c['selected_coordinates'], c['nonzero_coordinates']) for c in e['clients']]}
            for e in h]


tmp = Path(tempfile.mkdtemp(prefix='v9test_'))
REPORT = {'runner_v8_sha256': hashlib.sha256((EXP / 'fl_review_v8.py').read_bytes()).hexdigest(),
          'runner_v9_sha256': hashlib.sha256((EXP / 'fl_review_v9.py').read_bytes()).hexdigest(),
          'codec': 'lengths, error bounds, seeded determinism, unbiasedness, nonfinite rejection: passed', 'equivalence': []}
cases = [dict(dataset='mnist', variant='fedavg', lr=0.1, seed=52, rounds=3, local_steps=32),
         dict(dataset='mnist', variant='fp16', lr=0.1, seed=52, rounds=3, local_steps=32),
         dict(dataset='mnist', variant='less_frequent', lr=0.1, seed=52, rounds=2, local_steps=64),
         dict(dataset='mnist', variant='fixed10', lr=0.1, seed=52, rounds=3, local_steps=32),
         dict(dataset='mnist', variant='gap_weighted', lr=0.1, seed=52, rounds=3, local_steps=32)]
for j in cases:
    extra = {'wire_precision': 'float16'} if j['variant'] == 'less_frequent' else {}
    r8 = v8.run_one(args_for(v8, j, tmp / 'v8', **extra), j['seed'])
    r9 = v9.run_one(args_for(v9, j, tmp / 'v9', **extra), j['seed'])
    assert strip(rounds_of(r8)) == strip(rounds_of(r9)), j['variant']
    a8 = np.load(Path(r8['directory']) / 'final_model.npz')['global_vector']
    a9 = np.load(Path(r9['directory']) / 'final_model.npz')['global_vector']
    assert np.array_equal(a8, a9), j['variant']
    REPORT['equivalence'].append({'job': j, 'overrides': extra, 'identical': True, 'final_accuracy': r8['test_accuracy']})
    print('v8 == v9:', j['variant'], extra or '', 'final acc', r8['test_accuracy'])

# ---------------------------------------------------------------- 3. int8 runs and resume
d = 269322
blocks = (d + 511) // 512
packet = 24 + 4 * blocks + d
base = dict(dataset='mnist', variant='fedavg', lr=0.1, seed=53, rounds=4, local_steps=32)
two_way = args_for(v9, base, tmp / 'int8_full', wire_precision='int8')
full = v9.run_one(two_way, 53)
h = rounds_of(full)
assert all(c['upload_bytes'] == packet and c['download_bytes'] == packet for e in h for c in e['clients'])
interrupted = args_for(v9, base, tmp / 'int8_resume', wire_precision='int8')
part = v9.run_one(interrupted, 53, stop_after_round=2)
assert part['completed'] is False
resumed = v9.run_one(args_for(v9, base, tmp / 'int8_resume', wire_precision='int8'), 53)
assert strip(rounds_of(resumed)) == strip(h)
assert np.array_equal(np.load(Path(resumed['directory']) / 'final_model.npz')['global_vector'],
                      np.load(Path(full['directory']) / 'final_model.npz')['global_vector'])
print('int8 two-way: packet', packet, 'B both ways; resume matches; acc by round', [e['test_accuracy'] for e in h])
up = v9.run_one(args_for(v9, dict(base, rounds=2, local_steps=64), tmp / 'int8_up', wire_precision='float16', uplink_int8=True), 53)
h = rounds_of(up)
assert all(c['upload_bytes'] == packet and c['download_bytes'] == 24 + 2 * d for e in h for c in e['clients'])
print('int8 uplink + FP16 downlink: up', packet, 'down', 24 + 2 * d, 'acc by round', [e['test_accuracy'] for e in h])
ref = v9.run_one(args_for(v9, dict(base, rounds=4), tmp / 'fp16_ref', wire_precision='float16'), 53)
print('FP16 reference, same seed: acc by round', [e['test_accuracy'] for e in rounds_of(ref)])
try:
    v9.run_one(args_for(v9, dict(base, participation=0.5), tmp / 'bad', wire_precision='int8'), 53)
    raise AssertionError('partial participation accepted')
except ValueError:
    pass
shutil.rmtree(tmp)
REPORT.update(int8_packet_bytes_mnist=packet, int8_two_way_resume_identical=True, int8_two_way_rejects_partial_participation=True, passed=True)
(EXP.parent / 'verification' / 'runner_v9_check.json').write_text(json.dumps(REPORT, indent=1))
print('ALL v9 TESTS PASSED')
