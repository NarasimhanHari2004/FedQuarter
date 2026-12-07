"""Locked validation-only tuning and an fixed-work MNIST and Fashion-MNIST study."""
import argparse,concurrent.futures,contextlib,hashlib,json,multiprocessing,time
from datetime import datetime,timezone
from pathlib import Path
import fl_strengthened_v6 as fl
ROOT=Path(__file__).resolve().parents[1]
METHODS=list(fl.REQUESTED_METHODS)+['fixed_topk_ef','scheduled_topk_ef','gap_sample']
RATES=[.01,.03,.1]
MAIN_SEEDS=[52,53,54]
TUNING_SEED=1001

def flags(job,data_dir,run_dir,validation):
    method='proposed' if job['method']=='gap_sample' else job['method']
    mult=32 if method=='dgc' else 1
    args=['--method',method,'--dataset',job['dataset'],'--model','mlp',
        '--num_clients','10','--alpha','.5','--participation','1',
        '--comm_rounds',str(job['periods']*mult),'--local_epochs','1',
        '--local_steps','32','--batch_size','128','--lr',str(job['lr']),
        '--lr_schedule','cosine','--proximal_coef','.01','--k0','.1','--kmin','.01',
        '--sparsity','.5','--client_test_split','.2','--runs','1','--threads','1',
        '--checkpoint_every',str(5*mult),'--eval_every',str((5 if validation else 1)*mult),
        '--dgc_warmup_rounds',str(4*mult),'--prior_local_steps','8','--prior_prox_steps','4',
        '--data_dir',str(data_dir),'--checkpoint_dir',str(Path(run_dir)/'runs'),
        '--no_cuda','--tensor_batches']
    if validation:args.append('--validation_only')
    if job['method']=='gap_sample':args+=['--aggregation','sample']
    return args

def run_job(job,data_dir,run_dir,validation):
    a=fl.parser().parse_args(flags(job,data_dir,run_dir,validation))
    logs=Path(run_dir)/'console';logs.mkdir(parents=True,exist_ok=True)
    label=f"{job['dataset']}_{job['method']}_lr{job['lr']}_seed{job['seed']}"
    started=time.perf_counter()
    with (logs/f'{label}.log').open('a',buffering=1) as stream:
        with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):r=fl.run_one(a,job['seed'])
    actual=next((Path(run_dir)/'runs').glob('*_'+r['identity'][:16]))
    m=json.loads((actual/'manifest.json').read_text())
    sizes=[len(v) for v in m['holdout_indices']]
    va=sum(x*n for x,n in zip(r['client_holdout_accuracy'],sizes))/sum(sizes)
    pa=(sum(x*n for x,n in zip(r['personalized_holdout_accuracy'],sizes))/sum(sizes)
        if r['personalized_holdout_accuracy'] is not None else None)
    return {'job':job,'identity':r['identity'],'directory':str(actual.resolve()),
        'validation_accuracy':va,'personalized_validation_accuracy':pa,
        'selection_score':pa if job['method']=='prior' else va,'test_accuracy':r['test_accuracy'],
        'training_elapsed_seconds':r['training_elapsed_seconds'],
        'launcher_elapsed_seconds':time.perf_counter()-started}

def freeze(path,value):
    if path.exists():
        if json.loads(path.read_text())!=value:raise RuntimeError(f'Frozen protocol mismatch: {path}')
    else:fl.atomic_save(path,value)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['tune','main'],required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--data_dir',type=Path,required=True)
    p.add_argument('--root',type=Path,default=ROOT/'strengthened_study/gray')
    a=p.parse_args();a.root.mkdir(exist_ok=True,parents=True)
    datasets=['mnist','fmnist']
    protocol={'version':'strengthened-gray-study-v1','datasets':datasets,'main_methods':METHODS,
        'learning_rate_candidates':RATES,'tuning_seed':TUNING_SEED,'main_seeds':MAIN_SEEDS,
        'tuning_periods':20,'main_periods':50,'backward_steps_per_client_per_period':32,
        'dgc_syncs_per_period':32,'feddst_extra_backward_passes':'Up to one/client/period, counted separately',
        'proposed_calibration':'One extra 32-step pass per client, counted separately',
        'prior':'8 outer x 4 inner steps; 32 backward passes, repeated batches',
        'learning_rate_schedule':'Cosine from base to .05 times base; horizon-specific',
        'selection':'Highest FINAL size-weighted client-holdout accuracy (personalized for PRIOR, global otherwise); lower LR breaks ties; no test access',
        'primary_endpoint':'Final configured period on full official test set; test opened only after tuning is locked',
        'secondary_endpoints':'Accuracy against serialized two-way bytes and actual backward passes',
        'batch_sampler':'Uniform with replacement, 128 examples/batch; every allocated training example eligible',
        'data':'Original training data split 80/20 per client; no official test selection',
        'model':'MLP 784-256-256-10; same architecture as historical but different work/sampling protocol',
        'clients':10,'dirichlet_alpha':.5,'participation':1.,
        'scheduled_baseline':'Ruan two-level .15/.05/.15 retention schedule on local deltas with EF; fixed midpoint; adaptation, not original SGD reproduction',
        'source_sha256':hashlib.sha256(Path(fl.__file__).read_bytes()).hexdigest(),
        'batch_pipeline_sha256':hashlib.sha256(Path(fl.__file__).with_name('tensor_batches.py').read_bytes()).hexdigest(),
        'historical_results':'Previous 105 runs retained separately and never pooled'}
    freeze(a.root/'protocol.json',protocol)
    if a.stage=='tune':
        jobs=[{'dataset':d,'method':m,'lr':lr,'seed':TUNING_SEED,'periods':20}
              for d in datasets for lr in RATES for m in METHODS]
    else:
        selection=json.loads((a.root/'selection.json').read_text())
        jobs=[{'dataset':d,'method':m,'lr':selection['selected'][d][m]['lr'],'seed':seed,'periods':50}
              for d in datasets for seed in MAIN_SEEDS for m in METHODS]
    stage=a.root/a.stage;stage.mkdir(exist_ok=True);freeze(stage/'jobs.json',jobs)
    print(f'Frozen {len(jobs)} {a.stage} jobs',flush=True)
    records=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(run_job,j,a.data_dir.resolve(),stage.resolve(),a.stage=='tune'):j for j in jobs}
        for future in concurrent.futures.as_completed(futures):
            j=futures[future]
            try:r=future.result()
            except Exception as e:r={'job':j,'error':repr(e)}
            records.append(r);fl.atomic_save(stage/'index.json',records)
            print(f'{len(records)}/{len(jobs)} '+json.dumps(r),flush=True)
    if a.stage=='tune':
        selected={}
        for d in datasets:
            selected[d]={}
            for m in METHODS:
                candidates=[r for r in records if r['job']['dataset']==d and r['job']['method']==m and 'error' not in r]
                if not candidates:raise RuntimeError(f'All tuning candidates failed: {d}/{m}')
                winner=sorted(candidates,key=lambda r:(-r['selection_score'],r['job']['lr']))[0]
                selected[d][m]={'lr':winner['job']['lr'],'validation_accuracy':winner['validation_accuracy'],
                    'personalized_validation_accuracy':winner['personalized_validation_accuracy'],
                    'selection_score':winner['selection_score'],'tuning_identity':winner['identity']}
        fl.atomic_save(a.root/'selection.json',{'selected_utc':datetime.now(timezone.utc).isoformat(),
            'selected':selected,'criterion':protocol['selection'],'failed_candidates':[r for r in records if 'error' in r],
            'official_test_accessed_in_tuning':False})
    if a.stage=='main' and any('error' in r for r in records):raise SystemExit('Main failures retained; no scores invented.')
    print('STAGE COMPLETED',flush=True)

if __name__=='__main__':main()
