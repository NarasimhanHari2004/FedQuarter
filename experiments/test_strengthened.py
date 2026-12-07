"""Meaningful CPU software checks only; no benchmark performance claims."""
import copy
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
import fl_strengthened_v6 as fl


def check_added_methods(checks):
    # DGC hand-computed two-step memory: selected momentum is cleared too.
    zero = torch.zeros(4)
    q, m, r, idx = fl.dgc_compress(torch.tensor([4.,2.,1.,0.]), zero, zero, [4], .5, .9)
    assert torch.equal(q, torch.tensor([4.,2.,0.,0.]))
    assert torch.equal(m, torch.tensor([0.,0.,1.,0.])) and torch.equal(m, r)
    q2, m2, r2, _ = fl.dgc_compress(zero, m, r, [4], .5, .9)
    assert torch.allclose(q2, torch.tensor([0.,0.,1.9,0.]))
    assert m2.norm() == 0 and r2.norm() == 0
    dense, dense_m, _, pos = fl.dgc_compress(torch.ones(4), torch.ones(4), zero, [4], 1., .9)
    assert pos is None and torch.equal(dense, dense_m) and torch.allclose(dense, torch.ones(4)*1.9)
    checks.append('DGC analytic memory recurrence, dense momentum, layer selection, momentum masking')

    # Inactive index 2 must regrow because its UNMASKED gradient is largest.
    vector = torch.tensor([.1,5.,0.,0.])
    mask = torch.tensor([True,True,False,False])
    layout = [(0,4,True,'weight')]
    value, grown_mask, count = fl.dst_readjust(vector, mask, torch.tensor([.01,.02,9.,1.]), layout, .5)
    assert count == 1 and grown_mask.tolist() == [False,True,True,False]
    assert torch.equal(value, torch.tensor([0.,5.,0.,0.]))
    # A sparse packet must preserve an active zero (the newly grown connection).
    packet = fl.encode_packet(value, grown_mask.nonzero(as_tuple=True)[0])
    received, received_mask = fl.sparse_mask_from_packet(packet, 'cpu')
    assert torch.equal(received, value) and torch.equal(received_mask, grown_mask)
    values = [torch.tensor([2.,0.,4.,0.]), torch.tensor([0.,10.,8.,0.])]
    masks = [torch.tensor([1,0,1,0],dtype=torch.bool),torch.tensor([0,1,1,0],dtype=torch.bool)]
    average, mask = fl.feddst_aggregate(values,masks,[1,3],layout,.25)
    assert torch.equal(average, torch.tensor([2.,10.,7.,0.]))
    assert mask.tolist() == [True,True,True,False]
    checks.append('FedDST inactive-gradient regrowth, zero-valued mask codec, coordinate-weighted aggregation')

    # Closed-form one-step PRIOR check, independent of the implementation's autograd.
    args = fl.parser().parse_args(['--method','PRIOR','--prior_local_steps','1',
                                  '--prior_prox_steps','1','--prior_lambda','2',
                                  '--prior_eta','.1','--prior_personal_lr','.05','--lr','.1'])
    model = torch.nn.Linear(1,2,bias=False)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.ones(1,1),torch.zeros(1,dtype=torch.long)))
    delta, local, personalized, steps = fl.prior_local(
        model,torch.zeros(2),loader,args,torch.tensor([2.,0.]),torch.tensor([1.,0.]))
    # center=[-.1,0], CE gradient=[-.5,.5]; theta=[.015,-.025].
    assert steps == 1 and torch.allclose(personalized,torch.tensor([.015,-.025]),atol=1e-7)
    assert torch.allclose(local,torch.tensor([.023,-.005]),atol=1e-7) and torch.equal(delta,local)
    checks.append('PRIOR MEG analytic mean shift, proximal personalized update, and outer update')
    for spelling, canonical in [('FedAvg','fedavg'),('FedProx','fedprox'),('Scaffold','scaffold'),
                                ('DGC','dgc'),('Fixed-K','fixed_topk'),('PRIOR','prior'),
                                ('FedDsT','feddst'),('Proposed','proposed')]:
        assert fl.parser().parse_args(['--method',spelling]).method == canonical
    checks.append('all eight requested method names and capitalization aliases accepted')


def equivalent(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a
                                          if k not in {"elapsed_seconds"})
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    return a == b


def main():
    torch.set_num_threads(1)
    checks = []
    check_added_methods(checks)
    expected = [("mlp",10,1,28,269322), ("convnet",10,1,28,1663370),
                ("lenet",10,1,28,61706), ("vgg",10,3,32,9231114)]
    for name, nc, channels, size, count in expected:
        model = fl.get_model(name, nc, channels, size)
        assert sum(p.numel() for p in model.parameters()) == count
        assert model(torch.zeros(2, channels, size, size)).shape == (2, nc)
    assert fl.get_model("mlp",10,3,32)(torch.zeros(2,3,32,32)).shape == (2,10)
    for name in ('mlp','convnet','lenet','vgg'):
        model = fl.get_model(name,100,3,32)
        loss = torch.nn.functional.cross_entropy(model(torch.zeros(2,3,32,32)), torch.tensor([0,99]))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    checks.append('all four networks: 3x32x32 / 100-class forward and backward fixtures')
    checks.append("architecture parameter counts, outputs, and CIFAR MLP dimensions")

    # Encoding must count selected zeros and all indices, not only nonzeros.
    vector = torch.tensor([4., -4., 1., 0., 0., 0.])
    compressed, residual, idx = fl.topk_compress(vector, .5)
    assert idx.tolist() == [0,1,2]
    assert torch.equal(compressed + residual, vector)
    tied = fl.topk_compress(torch.ones(12), .25)[2]
    assert tied.tolist() == [0,1,2]
    for sparse in (False, True):
        pos = torch.tensor([0,3,4]) if sparse else None
        transmitted = vector.clone() if pos is None else torch.tensor([4.,0.,0.,0.,0.,0.])
        encoded = fl.encode_packet(transmitted, pos, gap=1234.)
        decoded, gap = fl.decode_packet(encoded, "cpu")
        assert torch.equal(decoded, transmitted) and gap == 1234.
        assert len(encoded) == 24+8+(8*len(pos) if sparse else 4*len(vector))
        try:
            fl.decode_packet(encoded[:-1], "cpu")
            raise AssertionError("Truncated payload accepted")
        except ValueError:
            pass
    checks.append("global Top-K ties, residual identity, exact codec bytes, malformed packet rejection")
    # Confirm actual group-sum gap differs from concatenated Euclidean norm.
    assert fl.tensor_gap(torch.tensor([3.,4.]), [1,1]) == 7.
    gamma = np.log(10.)/4
    assert abs(fl.retention(4.,gamma,.1,.01)-.01) < 1e-12
    assert fl.retention(0.,gamma,.1,.01) == .1
    weights = fl.stable_weights([10,10],[10000,10001])
    assert torch.isfinite(weights).all() and abs(float(weights.sum())-1) < 1e-12
    checks.append("grouped gap, decreasing calibration, extreme-gap stable aggregation")
    # Local gradient correction leaves dormant scores zero in the supplied FedDST fragment.
    gradient = torch.tensor([2., 5., 7.])
    mask = torch.tensor([True, False, False])
    gradient *= mask.float()
    assert gradient[~mask].abs().sum() == 0
    assert torch.exp(-torch.tensor([1000.,1001.],dtype=torch.float32)).sum() == 0
    checks.append("reproduced supplied masked-regrowth and float32-weight-underflow failure modes")
    for seed in (1,42,43):
        labels = np.arange(120) % 10
        partitions = fl.partition_indices(labels,3,.8,seed)
        assert sorted(sum(partitions,[])) == list(range(120))
        assert partitions == fl.partition_indices(labels,3,.8,seed)
    checks.append("Dirichlet exact coverage, no duplicates, deterministic partitions")

    with tempfile.TemporaryDirectory() as directory:
        for method in fl.METHODS:
            args = fl.parser().parse_args([
                "--method",method,"--dataset","synthetic_check","--model","mlp",
                "--num_clients","3","--comm_rounds","3","--local_epochs","1",
                "--batch_size","32","--alpha",".8","--participation",".67",
                "--local_steps","2","--lr_schedule","cosine",
                "--client_test_split",".2","--checkpoint_every","1","--runs","1","--no_cuda",
                "--aggregation", "uniform" if method == "scaffold" else "auto",
                "--checkpoint_dir",str(Path(directory)/"uninterrupted")])
            full = fl.run_one(args,42)
            other = copy.copy(args)
            other.checkpoint_dir = str(Path(directory)/"resumed")
            partial = fl.run_one(other,42,stop_after_round=1)
            assert not partial["completed"]
            resumed = fl.run_one(other,42)
            full_state = torch.load(Path(full["directory"])/"checkpoint.pt",
                                    map_location="cpu",weights_only=False)
            restored = torch.load(Path(resumed["directory"])/"checkpoint.pt",
                                  map_location="cpu",weights_only=False)
            for field in ("global","residuals","client_controls","control","history","gamma","round_next",
                          "dgc_momentum","server_mask","dst_masks","prior_initial","prior_last","prior_personalized"):
                assert equivalent(full_state[field],restored[field]), (method,field)
            assert full["test_accuracy"] == resumed["test_accuracy"]
            assert full["total_application_bytes"] == resumed["total_application_bytes"]
            if method == 'prior':
                assert any(a is not None for a in full['personalized_holdout_accuracy'])
                assert any(float((personal-full_state['prior_last'][i]).norm()) > 0
                           for i,personal in full_state['prior_personalized'].items())
            if method == 'feddst':
                assert not torch.count_nonzero(full_state['global'][~full_state['server_mask']])
                assert full_state['history'][0]['clients'][0]['regrown_coordinates'] > 0
            assert fl.run_one(other,42) == resumed  # Completed result caching.
            # Crash between final checkpoint and result publication: reconstruct without training.
            Path(resumed["directory"],"result.json").unlink()
            reconstructed = fl.run_one(other,42)
            assert reconstructed == resumed
            checks.append(f"{method}: bitwise CPU state after partial-participation restart; completion recovery")
        other.no_resume = True
        fresh = fl.run_one(other,42)
        assert fresh["directory"] != resumed["directory"]
        assert Path(resumed["directory"],"result.json").exists()
        checks.append("fresh attempt isolation preserves previous completed run")
    record = {
        "status":"passed", "checks":checks, "torch":torch.__version__,
        "runner_version": fl.VERSION,
        "runner_sha256": hashlib.sha256(Path(fl.__file__).read_bytes()).hexdigest(),
        "requested_methods": list(fl.REQUESTED_METHODS),
        "numpy":np.__version__, "device":"CPU",
        "benchmark_runs":0, "data":"synthetic random-label software fixtures only",
        "limitations":"No GPU restart test, network transport benchmark, or MNIST/CIFAR performance validation."
    }
    output = Path(__file__).resolve().parents[1]/"strengthened_build/software_checks.json"
    output.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record,indent=2))


if __name__ == "__main__":
    main()
