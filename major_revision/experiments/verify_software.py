"""Software correctness checks on synthetic data only; not paper experiments."""
import copy,hashlib,importlib.util,json,sys,tempfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments'))
import fl_strengthened_v6 as old
import fl_review_v8 as new
def args(module,directory,method='proposed',extras=()):
    flags=['--method',method,'--dataset','synthetic_check','--model','mlp','--num_clients','4','--alpha','.5',
           '--comm_rounds','3','--local_epochs','1','--local_steps','2','--batch_size','8','--lr','.03',
           '--client_test_split','.2','--threads','1','--checkpoint_every','1','--no_cuda','--tensor_batches',
           '--checkpoint_dir',str(directory)]
    return module.parser().parse_args(flags+list(extras))
def vector(result):
    p=Path(result['directory'])/'checkpoint.pt'
    return torch.load(p,map_location='cpu',weights_only=False)['global']
def main():
    checks=[];torch.set_num_threads(1)
    x=torch.tensor([0.,.123456,100.,-.25]);packet=new.encode_exchange(x,precision='float16');y,_=new.decode_exchange(packet,'cpu')
    assert len(packet)==24+2*x.numel() and torch.equal(y,x.half().float());checks.append('Actual float16 roundtrip and bytes')
    mask=torch.tensor([1,0,1,0],dtype=torch.bool)
    first=new.encode_masked(x,mask);a,m=new.decode_masked(first,'cpu')
    next_packet=new.encode_masked(x,mask,mask);b,n=new.decode_masked(next_packet,'cpu',mask)
    assert len(first)==24+1+8 and len(next_packet)==24+8 and torch.equal(a,b) and torch.equal(m,n)
    checks.append('Packed masks, selected zeros and cached mask reconstruction')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        original=old.run_one(args(old,p/'original'),42);standard=new.run_one(args(new,p/'standard'),42)
        assert torch.equal(vector(original),vector(standard))
        assert original['total_application_bytes']==standard['total_application_bytes']
        checks.append('Unchanged FP32 algorithm exactly matches historical v6 on synthetic recurrence')
        partial_args=args(new,p/'resume');new.run_one(partial_args,42,stop_after_round=1)
        resumed=new.run_one(partial_args,42);assert torch.equal(vector(standard),vector(resumed));checks.append('Exact checkpoint resume')
        for name,method,extras in [('half','fedavg',['--wire_precision','float16']),('masks','feddst',['--cached_masks','--sparsity','.8','--dst_adjust_interval','10']),('available','proposed',['--participation','.5','--calibration','first_active'])]:
            result=new.run_one(args(new,p/name,method,extras),43);assert result['completed'] and torch.isfinite(vector(result)).all()
            if name=='available':
                h=json.loads((Path(result['directory'])/'rounds.json').read_text());assert result['setup']['clients']==h[0]['active_clients']
        checks.append('FP16, sparse-mask and first-available calibration end-to-end recurrence')
    report={'status':'passed','synthetic_only':True,'checks':checks,'runner_sha256':hashlib.sha256(Path(new.__file__).read_bytes()).hexdigest()}
    (ROOT/'major_revision/software_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
if __name__=='__main__':main()

