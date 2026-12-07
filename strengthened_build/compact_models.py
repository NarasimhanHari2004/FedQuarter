"""Retain completed model tensors without unnecessary optimizer memories.

The per-model lock prevents a concurrent snapshot and verification job from
publishing competing serialized versions of the same completed model.
"""
import fcntl,hashlib,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def ensure_final_model(result):
    result=Path(result);checkpoint=result.with_name('checkpoint.pt');final=result.with_name('final_model.pt')
    with result.with_name('.compact.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if final.exists():return final
        if not checkpoint.exists():raise FileNotFoundError(checkpoint)
        os.environ.setdefault('OMP_NUM_THREADS','1')
        try:import torch
        except ImportError:
            sys.path.insert(0,str(ROOT.parents[1]/'.deps'));import torch
        torch.set_num_threads(1)
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        compact={k:state[k] for k in ['identity','metadata','global','round_next','prior_personalized']}
        compact['kind']='Completed final model; unused optimizer/residual memory omitted'
        compact['full_training_checkpoint_sha256']=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        tmp=final.with_suffix('.tmp');torch.save(compact,tmp);tmp.replace(final)
        return final
