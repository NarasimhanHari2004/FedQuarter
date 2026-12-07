"""Frozen reviewer-response jobs. Test data never select learning rates."""
import argparse,concurrent.futures,contextlib,hashlib,json,multiprocessing,traceback
from pathlib import Path
import fl_review_v8 as fl
ROOT=Path(__file__).resolve().parents[2];REV=ROOT/'major_revision'
DS=['mnist','fmnist','cifar10','cifar100'];VARIANTS=['fp16','less_frequent','fixed_matched','feddst80']
def write(p,v):fl.atomic_save(p,v)
def freeze(p,v):
    if p.exists():assert json.loads(p.read_text())==v,f'Frozen protocol changed: {p}'
    else:write(p,v)
def retentions():
    rows=json.loads((ROOT/'strengthened_build/generated/all_run_metrics.json').read_text());out={}
    for ds in DS:
        total=den=0
        for r in rows:
            if r['kind']!='main' or r['dataset']!=ds or r['method']!='proposed':continue
            folder=ROOT/r['directory'];m=json.loads((folder/'manifest.json').read_text());h=json.loads((folder/'rounds.json').read_text())
            for e in h:
                total+=sum(c['selected_coordinates'] for c in e['clients']);den+=len(e['clients'])*m['parameter_count']
        out[ds]=total/den
    return out
def job(ds,v,lr,seed,periods,**kwargs):
    return dict(dataset=ds,variant=v,lr=lr,seed=seed,rounds=periods//2 if v=='less_frequent' else periods,
                local_steps=64 if v=='less_frequent' else 32,**kwargs)
def arguments(j,data,output):
    method={'fp16':'fedavg','less_frequent':'fedavg','fixed_matched':'fixed_topk_ef','fixed10':'fixed_topk_ef',
            'gap_weighted':'proposed','gap_sample':'proposed','gap_noef':'proposed','feddst80':'feddst'}.get(j['variant'],j['variant'])
    flags=['--method',method,'--dataset',j['dataset'],'--model',j.get('model','mlp' if 'mnist' in j['dataset'] else 'lenet'),
           '--num_clients',str(j.get('num_clients',10)),'--alpha',str(j.get('alpha',.5)),
           '--participation',str(j.get('participation',1.)),'--comm_rounds',str(j['rounds']),
           '--local_epochs','1','--local_steps',str(j['local_steps']),'--batch_size','128','--lr',str(j['lr']),
           '--lr_schedule','cosine','--client_test_split','.2','--proximal_coef','.01',
           '--k0',str(j.get('retention',.1) if j['variant']=='fixed_matched' else j.get('k0',.1)),
           '--kmin',str(j.get('kmin',.01)),'--sparsity','.8','--dst_adjust_interval','10',
           '--temperature',str(j.get('tau',1.)),'--calibration',j.get('calibration','all'),
           '--eval_every',str(j.get('eval_every',5 if j.get('validation_only') else 1)),
           '--checkpoint_every','1' if j.get('trace') else '5','--threads','1','--runs','1','--no_cuda','--tensor_batches',
           '--data_dir',str(data),'--checkpoint_dir',str(output)]
    if j['variant']=='fp16':flags+=['--wire_precision','float16']
    if j['variant']=='feddst80':flags+=['--cached_masks']
    if j['variant']=='gap_sample':flags+=['--aggregation','sample']
    if j['variant']=='gap_noef':flags+=['--no_error_feedback']
    if j.get('validation_only'):flags+=['--validation_only']
    if j.get('trace'):flags+=['--trace']
    if j.get('schedule_horizon'):flags+=['--schedule_horizon',str(j['schedule_horizon'])]
    return fl.parser().parse_args(flags)
def run_job(j,data,stage):
    key=fl.digest(j)[:16];console=stage/'console';console.mkdir(exist_ok=True,parents=True);fl.TRACE=[]
    with (console/(key+'.log')).open('a',buffering=1) as stream,contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
        try:
            result=fl.run_one(arguments(j,data,stage/'runs'),j['seed'])
            if j.get('validation_only'):
                m=json.loads((Path(result['directory'])/'manifest.json').read_text());sizes=[len(x) for x in m['holdout_indices']]
                result['validation_score']=sum(n*x for n,x in zip(sizes,result['client_holdout_accuracy']) if n)/sum(sizes)
            status='completed'
        except FloatingPointError as error:
            result={'error':repr(error)};status='numerical_failure';traceback.print_exc()
        except Exception as error:
            result={'error':repr(error)};status='execution_error';traceback.print_exc()
    if j.get('trace'):write(stage/'traces'/(key+'.json'),fl.TRACE)
    return {'job':j,'status':status,**result}
def execute(stage,jobs,data,workers):
    folder=REV/stage;folder.mkdir(exist_ok=True,parents=True);freeze(folder/'jobs.json',jobs)
    records={fl.digest(r['job']):r for r in json.loads((folder/'index.json').read_text())} if (folder/'index.json').exists() else {}
    pending=[j for j in jobs if fl.digest(j) not in records]
    print(stage,'recorded',len(records),'pending',len(pending),flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(run_job,j,data,folder):j for j in pending}
        for f in concurrent.futures.as_completed(futures):
            j=futures[f]
            try:r=f.result()
            except Exception as e:r={'job':j,'status':'execution_error','error':repr(e)}
            records[fl.digest(j)]=r;write(folder/'index.json',list(records.values()))
            print(json.dumps({'stage':stage,'recorded':len(records),'total':len(jobs),'job':j,'status':r['status'],
                              'test_accuracy':r.get('test_accuracy'),'validation_score':r.get('validation_score')}),flush=True)
    if any(x['status']=='execution_error' for x in records.values()):raise RuntimeError('Execution errors retained. Inspect before continuing.')
    return list(records.values())
def perform(stage,data,workers):
    ret=retentions();freeze(REV/'matched_retention.json',ret)
    freeze(REV/'protocol.json',{'version':'review-recovered-v8','old_results_seen':True,'excluded_lost_local_phase':True,
           'runner_sha256':hashlib.sha256(Path(fl.__file__).read_bytes()).hexdigest(),
           'launcher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'datasets':DS,'main_seeds':[52,53,54,55,56],'tuning_seed':1001,
           'budgets':[.25,.5,.75,1.],'targets':{'mnist':[90,95,97],'fmnist':[75,80,85],'cifar10':[40,50,60],'cifar100':[15,20,25,30]},
           'scope':'Actual application serialization and CPU simulation; no measured physical network, energy, deployment or security outcomes.',
           'matched_retention':'Retrospective original training-coordinate means; test accuracy not used.',
           'calibration_cost':'All startup bytes and optimizer steps included. First-active subset tested separately.'})
    if stage=='tune':
        jobs=[job(ds,v,lr,1001,20,retention=ret[ds],validation_only=True,eval_every=5) for ds in DS for v in VARIANTS for lr in ([.01,.03,.1] if 'mnist' in ds else [.03,.1,.3])]
        rows=execute(stage,jobs,data,workers);selection={}
        for ds in DS:
            selection[ds]={}
            for v in VARIANTS:
                valid=[r for r in rows if r['job']['dataset']==ds and r['job']['variant']==v and r['status']=='completed']
                best=sorted(valid,key=lambda r:(-r['validation_score'],r['job']['lr']))[0]
                selection[ds][v]={'lr':best['job']['lr'],'validation_score':best['validation_score'],'identity':best['identity']}
        write(REV/'selection.json',{'official_test_used':False,'selected':selection})
    elif stage=='main':
        selected=json.loads((REV/'selection.json').read_text())['selected'];old=json.loads((ROOT/'strengthened_build/generated/summary.json').read_text())['groups'];jobs=[]
        for ds in DS:
            periods=50 if 'mnist' in ds else 100
            for v in VARIANTS:
                jobs.extend(job(ds,v,selected[ds][v]['lr'],seed,periods,retention=ret[ds]) for seed in ([52,53,54] if v=='feddst80' else [52,53,54,55,56]))
            for variant,method in [('gap_weighted','proposed'),('fixed10','fixed_topk_ef')]:
                jobs.extend(job(ds,variant,old[ds][method]['lr'],seed,periods) for seed in [55,56])
        execute(stage,jobs,data,workers)
    elif stage=='diagnostics':
        jobs=[job('cifar10',v,.3,54,10,model='mlp',trace=True,schedule_horizon=100) for v in ['gap_weighted','gap_sample','gap_noef','fixed10']]
        jobs.extend(job('cifar10',v,lr,54,10,model='mlp',trace=True,schedule_horizon=100) for v in ['gap_weighted','gap_sample'] for lr in [.03,.1])
        jobs.append(job('cifar10','gap_weighted',.3,54,10,model='mlp',trace=True,k0=.1,kmin=.1,schedule_horizon=100))
        execute(stage,jobs,data,workers)
    elif stage=='mechanism':
        jobs=[]
        for ds in ['fmnist','cifar100']:
            for seed in [72,73,74]:
                for tau in [0.,.1,1.,10.]:jobs.append(job(ds,'gap_weighted',.1 if ds=='fmnist' else .3,seed,50 if ds=='fmnist' else 100,tau=tau))
                for k0,kmin in [(.05,.005),(.2,.02)]:jobs.append(job(ds,'gap_weighted',.1 if ds=='fmnist' else .3,seed,50 if ds=='fmnist' else 100,k0=k0,kmin=kmin))
        execute(stage,jobs,data,workers)
    elif stage=='availability':
        jobs=[job('fmnist',v,.1,seed,50,alpha=.1,participation=.3,calibration=cal) for v in ['gap_weighted','gap_sample'] for cal in ['all','first_active'] for seed in [82,83,84]]
        execute(stage,jobs,data,workers)
    elif stage=='scale_tune':
        jobs=[job('cifar100','fixed10',lr,1001,20,model='wide_mlp',num_clients=100,participation=.1,validation_only=True,eval_every=5) for lr in [.01,.03,.1]]
        rows=execute(stage,jobs,data,min(2,workers));best=sorted([r for r in rows if r['status']=='completed'],key=lambda r:(-r['validation_score'],r['job']['lr']))[0]
        write(REV/'scale_selection.json',{'lr':best['job']['lr'],'identity':best['identity'],'official_test_used':False})
    elif stage=='scale_main':
        lr=json.loads((REV/'scale_selection.json').read_text())['lr']
        jobs=[job('cifar100',v,lr,seed,100,model='wide_mlp',num_clients=100,participation=.1,calibration='first_active',eval_every=5) for v in ['gap_weighted','fixed10','fp16'] for seed in [92,93,94]]
        execute(stage,jobs,data,min(2,workers))
    else:raise ValueError(stage)
def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True);p.add_argument('--data_dir',type=Path,required=True);p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    perform(a.stage,a.data_dir.resolve(),a.workers)
if __name__=='__main__':main()

