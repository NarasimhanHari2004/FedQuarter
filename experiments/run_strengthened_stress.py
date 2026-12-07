"""Five-seed component study across heterogeneity and partial participation.

Shared LR selected using only a distinct FedProx validation run. This isolates
compression/aggregation choices from per-method hyperparameter selection.
"""
import argparse,concurrent.futures,contextlib,fcntl,hashlib,json,multiprocessing,subprocess,sys
from pathlib import Path
import fl_strengthened_v6 as fl
from run_strengthened_study import freeze
ROOT=Path(__file__).resolve().parents[1]
VARIANTS=['proposed','gap_sample','fixed_3_ef','fixed_10_ef','scheduled_10_ef']
SEEDS=[62,63,64,65,66]

def run(job,root,data):
    method={'gap_sample':'proposed','fixed_3_ef':'fixed_topk_ef','fixed_10_ef':'fixed_topk_ef',
            'scheduled_10_ef':'scheduled_topk_ef'}.get(job['variant'],job['variant'])
    flags=['--method',method,'--dataset','fmnist','--model','mlp','--num_clients','10',
      '--alpha',str(job['alpha']),'--participation',str(job['participation']),
      '--comm_rounds',str(job['periods']),'--local_epochs','1','--local_steps','32',
      '--batch_size','128','--lr',str(job['lr']),'--lr_schedule','cosine',
      '--client_test_split','.2','--k0','.03' if job['variant']=='fixed_3_ef' else '.1',
      '--kmin','.01','--proximal_coef','.01','--eval_every','5','--checkpoint_every','5',
      '--runs','1','--no_cuda','--tensor_batches','--data_dir',str(data),
      '--checkpoint_dir',str(root/'runs')]
    if job['validation']:flags.append('--validation_only')
    if job['variant']=='gap_sample':flags+=['--aggregation','sample']
    args=fl.parser().parse_args(flags)
    (root/'console').mkdir(exist_ok=True,parents=True)
    name=f"{job['variant']}_alpha{job['alpha']}_part{job['participation']}_seed{job['seed']}_lr{job['lr']}"
    with (root/'console'/f'{name}.log').open('a',buffering=1) as f:
        with contextlib.redirect_stdout(f),contextlib.redirect_stderr(f):r=fl.run_one(args,job['seed'])
    actual=next((root/'runs').glob(f"{method}_fmnist_mlp_{r['identity'][:16]}"))
    manifest=json.loads((actual/'manifest.json').read_text());sizes=[len(v) for v in manifest['holdout_indices']]
    return {'job':job,'identity':r['identity'],'directory':str(actual.resolve()),
      'validation_accuracy':sum(x*n for x,n in zip(r['client_holdout_accuracy'],sizes) if n)/sum(sizes),
      'test_accuracy':r['test_accuracy']}

def execute(jobs,root,data,workers):
    root.mkdir(exist_ok=True,parents=True);freeze(root/'jobs.json',jobs);records=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(run,j,root,data):j for j in jobs}
        for f in concurrent.futures.as_completed(futures):
            try:r=f.result()
            except Exception as e:r={'job':futures[f],'error':repr(e)}
            records.append(r);fl.atomic_save(root/'index.json',records)
            print(f'{len(records)}/{len(jobs)} '+json.dumps(r),flush=True)
    return records

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--data_dir',type=Path,required=True);a=p.parse_args()
    # Complete the matching all-method grayscale protocol before its controls.
    for stage in ['tune','main']:
        log=ROOT/'strengthened_build'/f'gray_{stage}_launcher.log'
        with (ROOT/'strengthened_build/.gray_tuning.lock').open('a') as lock, log.open('a',buffering=1) as stream:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            result=subprocess.run([sys.executable,str(ROOT/'experiments/run_strengthened_gray.py'),
                '--stage',stage,'--workers',str(a.workers),'--data_dir',str(a.data_dir.resolve())],
                stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT)
        if result.returncode:raise RuntimeError(f'Grayscale {stage} failed; inspect {log}')
    root=ROOT/'strengthened_study/stress'
    root.mkdir(exist_ok=True,parents=True)
    protocol={'dataset':'fmnist','model':'mlp','variants':VARIANTS,'seeds':SEEDS,'alphas':[.1,.5],
      'participation':[.3,1.],'periods':50,'local_steps':32,'batch_size':128,'holdout_fraction':.2,
      'tuning':{'source':'strengthened_study/gray/selection.json, fmnist/fedprox',
                'method':'fedprox','alpha':.5,'participation':1.,'seed':1001,'periods':20,'lr_candidates':[.01,.03,.1]},
      'selection':'Highest final global size-weighted client-holdout accuracy; lower LR breaks ties. Shared by all variants/conditions.',
      'primary_endpoint':'Final official test accuracy; all 100 runs reported',
      'primary_contrasts':'Proposed minus Gap-sample and Proposed minus Fixed-10-EF in every condition, paired by seed',
      'uncertainty':'Mean/sample SD; pointwise paired t confidence intervals, no familywise significance claim',
      'source_sha256':hashlib.sha256(Path(fl.__file__).read_bytes()).hexdigest(),
      'batch_pipeline_sha256':hashlib.sha256(Path(fl.__file__).with_name('tensor_batches.py').read_bytes()).hexdigest()}
    freeze(root/'protocol.json',protocol)
    best=json.loads((ROOT/'strengthened_study/gray/selection.json').read_text())['selected']['fmnist']['fedprox']
    selection={'lr':best['lr'],'validation_accuracy':best['validation_accuracy'],
      'tuning_identity':best['tuning_identity'],'test_used':False}
    freeze(root/'selection.json',selection)
    jobs=[dict(variant=v,alpha=alpha,participation=part,seed=seed,periods=50,lr=selection['lr'],validation=False)
       for alpha in [.1,.5] for part in [.3,1.] for seed in SEEDS for v in VARIANTS]
    records=execute(jobs,root/'main',a.data_dir.resolve(),a.workers)
    if any('error' in r for r in records):raise SystemExit('Recorded failures require inspection; no fabricated replacements.')
    with (ROOT/'strengthened_build/.architecture.lock').open('a') as lock, (ROOT/'strengthened_build/architecture_launcher.log').open('a',buffering=1) as stream:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        result=subprocess.run([sys.executable,str(ROOT/'experiments/run_strengthened_architecture.py'),
           '--workers',str(a.workers),'--data_dir',str(a.data_dir.resolve())],stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT)
    if result.returncode:raise RuntimeError('Architecture study failed; see its log')
    print('STRESS STUDY COMPLETE',flush=True)

if __name__=='__main__':main()
