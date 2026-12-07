"""Post-hoc controls for the reproduced round-two Gap-sample failure."""
import contextlib,hashlib,json,sys,traceback
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];REV=ROOT/'major_revision';sys.path.insert(0,str(REV/'experiments'))
import run_revision as runner
fl=runner.fl
def clean(x):
    if isinstance(x,float) and not np.isfinite(x):return str(x)
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):return [clean(v) for v in x]
    return x
def main():
    folder=REV/'forensic_followup';folder.mkdir(exist_ok=True)
    protocol={'reason':'Gap-sample at lr0.3 reproduced nonfinite loss during client2, round2, before aggregation.',
              'timing':'Controls added after inspecting that failure; no test-based method selection.',
              'controls':['same adaptive retention, no error feedback','fixed10 retention, sample aggregation'],
              'seed':54,'dataset':'cifar10','model':'mlp','diagnostic_rounds':10,'cosine_schedule_horizon':100,
              'runner_sha256':hashlib.sha256(Path(fl.__file__).read_bytes()).hexdigest()}
    runner.freeze(folder/'protocol.json',protocol);records=[]
    for label in ['gap_sample_noef','gap_sample_fixed10']:
        j=runner.job('cifar10','gap_sample',.3,54,10,model='mlp',trace=True,schedule_horizon=100)
        if label=='gap_sample_fixed10':j.update(k0=.1,kmin=.1)
        args=runner.arguments(j,Path(sys.argv[1]).resolve(),folder/'runs')
        if label=='gap_sample_noef':args.no_error_feedback=True
        fl.TRACE=[]
        with (folder/(label+'.log')).open('a',buffering=1) as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
            try:
                r=fl.run_one(args,54);status='completed'
            except FloatingPointError as e:r={'error':repr(e)};status='numerical_failure';traceback.print_exc()
        fl.atomic_save(folder/(label+'_trace.json'),clean(fl.TRACE))
        records.append({'label':label,'job':j,'status':status,**r});fl.atomic_save(folder/'index.json',records)
        print(label,status,flush=True)
    # Both failed adaptive configurations stop before second aggregation.
    candidates=[]
    for stage in ['diagnostics','forensic_followup']:
        for p in (REV/stage/'runs').glob('*/manifest.json'):
            m=json.loads(p.read_text());c=m['config']
            if m['seed']==54 and c['aggregation']=='sample' and c['lr']==.3 and c['kmin']==.01:
                cp=p.parent/'checkpoint.pt'
                state=torch.load(cp,weights_only=False,map_location='cpu',mmap=True)
                candidates.append((c['no_error_feedback'],state['round_next'],state['global'].clone(),str(p.parent.relative_to(REV))))
    before=next((r for r in candidates if not r[0] and r[1]==1),None)
    after=next((r for r in candidates if r[0] and r[1]==1),None)
    parity={'comparison_available':before is not None and after is not None}
    if parity['comparison_available']:
        parity.update(exact_first_round_global_equal=torch.equal(before[2],after[2]),
                      maximum_absolute_difference=float((before[2]-after[2]).abs().max()),sources=[before[3],after[3]])
    fl.atomic_save(folder/'first_round_parity.json',parity);print(parity)
if __name__=='__main__':main()

