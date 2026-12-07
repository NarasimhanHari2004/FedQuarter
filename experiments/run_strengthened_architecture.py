"""CIFAR-10 MLP control to decouple architecture sensitivity from dataset."""
import argparse,concurrent.futures,contextlib,hashlib,json,multiprocessing,sys
from pathlib import Path
import fl_strengthened_v6 as fl
from run_strengthened_study import freeze
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'strengthened_build'))
from study_outcomes import retained_failures,allowed_failure

def job_run(job,root,data):
    method='proposed' if job['method']=='gap_sample' else job['method']
    flags=['--method',method,'--dataset','cifar10','--model','mlp','--num_clients','10',
      '--alpha','.5','--participation','1','--comm_rounds',str(job['periods']),
      '--local_epochs','1','--local_steps','32','--batch_size','128','--lr',str(job['lr']),
      '--lr_schedule','cosine','--client_test_split','.2','--proximal_coef','.01',
      '--k0','.1','--kmin','.01','--eval_every','5' if job['validation'] else '1',
      '--checkpoint_every','5','--runs','1','--no_cuda','--tensor_batches',
      '--data_dir',str(data),'--checkpoint_dir',str(root/'runs')]
    if job['validation']:flags+=['--validation_only']
    if job['method']=='gap_sample':flags+=['--aggregation','sample']
    args=fl.parser().parse_args(flags);logs=root/'console';logs.mkdir(exist_ok=True,parents=True)
    with (logs/f"{job['method']}_lr{job['lr']}_seed{job['seed']}.log").open('a',buffering=1) as f:
        with contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):r=fl.run_one(args,job['seed'])
    folder=next((root/'runs').glob('*_'+r['identity'][:16]));manifest=json.loads((folder/'manifest.json').read_text())
    sizes=[len(x) for x in manifest['holdout_indices']]
    score=sum(x*n for x,n in zip(r['client_holdout_accuracy'],sizes) if n)/sum(sizes)
    return {'job':job,'identity':r['identity'],'directory':str(folder.resolve()),
            'validation_accuracy':score,'test_accuracy':r['test_accuracy']}

def execute(jobs,root,data,workers):
    root.mkdir(exist_ok=True,parents=True);freeze(root/'jobs.json',jobs);records=[]
    index=root/'index.json'
    if index.exists():
        previous=json.loads(index.read_text());key=lambda j:json.dumps(j,sort_keys=True)
        if len(previous)==len(jobs) and {key(r['job']) for r in previous}=={key(j) for j in jobs}:
            complete=True
            for r in previous:
                if 'error' in r:complete &= root.name=='main' and allowed_failure('architecture/main',r)
                else:
                    paths=list((root/'runs').glob('*_'+r['identity'][:16]+'/result.json'));complete &= len(paths)==1
                    if len(paths)==1:
                        saved=json.loads(paths[0].read_text());complete &= saved['completed'] and saved['identity']==r['identity'] and saved['test_accuracy']==r['test_accuracy']
            if complete:
                print(f'Complete {root.name} index reused: {len(previous)} outcomes',flush=True);return previous
    retained=retained_failures() if root.name=='main' else []
    todo=[]
    for j in jobs:
        prior=next((r for r in retained if r['job']==j),None)
        if prior is not None:records.append(prior)
        else:todo.append(j)
    if records:fl.atomic_save(root/'index.json',records)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(job_run,j,root,data):j for j in todo}
        for f in concurrent.futures.as_completed(pending):
            try:r=f.result()
            except Exception as e:r={'job':pending[f],'error':repr(e)}
            records.append(r);fl.atomic_save(root/'index.json',records)
            print(f'{len(records)}/{len(jobs)} '+json.dumps(r),flush=True)
    return records

def main():
    p=argparse.ArgumentParser();p.add_argument('--data_dir',type=Path,required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    root=ROOT/'strengthened_study/architecture';root.mkdir(parents=True,exist_ok=True)
    freeze(root/'protocol.json',{'dataset':'cifar10','model':'mlp','clients':10,'alpha':.5,'participation':1,
      'variants':['proposed','gap_sample','fixed_topk_ef'],'main_seeds':[52,53,54],
      'main_periods':100,'local_steps':32,'batch_size':128,'tuning_seed':1001,'tuning_method':'fedprox',
      'tuning_periods':20,'learning_rates':[.03,.1,.3],'selection':'Final size-weighted global holdout accuracy; lower LR tie-break. One shared setting for all three variants.',
      'purpose':'Architecture sensitivity on the same CIFAR-10 task; not a high-capacity vision benchmark',
      'source_sha256':hashlib.sha256(Path(fl.__file__).read_bytes()).hexdigest()})
    tune=[dict(method='fedprox',dataset='cifar10',seed=1001,lr=lr,periods=20,validation=True) for lr in [.03,.1,.3]]
    records=execute(tune,root/'tune',a.data_dir.resolve(),min(a.workers,3));valid=[r for r in records if 'error'not in r]
    if not valid:raise RuntimeError('No finite architecture tuning candidate')
    best=sorted(valid,key=lambda r:(-r['validation_accuracy'],r['job']['lr']))[0]
    freeze(root/'selection.json',{'lr':best['job']['lr'],'validation_accuracy':best['validation_accuracy'],'tuning_identity':best['identity'],'test_used':False})
    jobs=[dict(method=m,dataset='cifar10',seed=s,lr=best['job']['lr'],periods=100,validation=False)
          for s in [52,53,54] for m in ['proposed','gap_sample','fixed_topk_ef']]
    records=execute(jobs,root/'main',a.data_dir.resolve(),a.workers)
    if any('error'in r and not allowed_failure('architecture/main',r) for r in records):raise SystemExit('Unexpected architecture failure retained')
    print('ARCHITECTURE STUDY COMPLETE: 7 finite outcomes and 2 retained numerical failures',flush=True)

if __name__=='__main__':main()
