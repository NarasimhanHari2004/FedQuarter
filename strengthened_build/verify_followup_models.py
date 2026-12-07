"""Re-evaluate saved follow-up models without running any optimizer step."""
import argparse,concurrent.futures,hashlib,json,multiprocessing,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
import fl_strengthened_v6 as fl
import torch
import numpy as np
from torch.utils.data import Subset
from compact_models import ensure_final_model
from study_outcomes import require_complete,retained_failures,TOTAL_ATTEMPTS,TOTAL_COMPLETIONS
DATASET_HASHES={}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def verify(path,data_dir):
    path=Path(path);r=json.loads((path/'result.json').read_text());m=json.loads((path/'manifest.json').read_text())
    assert r['completed'] and r['identity']==m['identity']
    assert m['source_sha256']==sha(ROOT/'experiments/fl_strengthened_v6.py')
    assert m['batch_pipeline_sha256']==sha(ROOT/'experiments/tensor_batches.py')
    metadata={k:v for k,v in m.items() if k not in ['identity','train_indices','holdout_indices']}
    assert metadata==r['metadata'] and fl.digest(metadata)==r['identity']
    assert fl.digest({'train':m['train_indices'],'holdout':m['holdout_indices']})==m['partition_sha256']
    config=m['config'];args=fl.parser().parse_args(['--method',config['method']])
    for k,v in config.items():setattr(args,k,v)
    args.data_dir=data_dir;args.no_cuda=True;args.threads=1
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    train,holdout,test,classes,channels,size=fl.load_data(args)
    if config['dataset'] not in DATASET_HASHES:
        hasher=hashlib.sha256()
        for ds in (train,test):
            for attribute in ('data','targets'):
                array=np.ascontiguousarray(np.asarray(getattr(ds,attribute)))
                hasher.update(str((array.shape,str(array.dtype))).encode())
                hasher.update(memoryview(array).cast('B'))
        DATASET_HASHES[config['dataset']]=hasher.hexdigest()
    assert DATASET_HASHES[config['dataset']]==m['dataset_sha256']
    model=fl.get_model(args.model,classes,channels,size)
    assert sum(p.numel() for p in model.parameters())==m['parameter_count']
    checkpoint=path/'final_model.pt'
    if not checkpoint.exists():checkpoint=path/'checkpoint.pt'
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['identity']==m['identity'] and state['round_next']==config['comm_rounds']
    assert state['metadata']==metadata
    assert torch.isfinite(state['global']).all(),str(path)
    assert all(torch.isfinite(tensor).all() for tensor in state['prior_personalized'].values()),str(path)
    all_indices=sum(m['train_indices'],[])+sum(m['holdout_indices'],[])
    assert sorted(all_indices)==list(range(len(train)))
    test_acc=fl.evaluate(model,state['global'],test) if not config['validation_only'] else None
    client=[fl.evaluate(model,state['global'],Subset(holdout,ids)) if ids else None for ids in m['holdout_indices']]
    personal=None
    if config['method']=='prior':
        personal=[fl.evaluate(model,state['prior_personalized'][i],Subset(holdout,ids))
                  if ids and i in state['prior_personalized'] else None for i,ids in enumerate(m['holdout_indices'])]
    history=json.loads((path/'rounds.json').read_text())
    assert len(history)==config['comm_rounds']
    assert [x['round'] for x in history]==list(range(1,len(history)+1))
    assert history[-1]['test_accuracy']==r['test_accuracy']
    active_count=max(1,int(config['num_clients']*config['participation']))
    main_steps=1 if config['method']=='dgc' else config['local_steps']
    for event in history:
        clients=event['clients']
        assert len(clients)==active_count and len(set(event['active_clients']))==active_count
        assert {c['client'] for c in clients}==set(event['active_clients'])
        for direction in ('upload_bytes','download_bytes'):
            assert sum(c[direction] for c in clients)==event[direction]
        for c in clients:
            assert c['train_samples']==len(m['train_indices'][c['client']])
            assert c['local_steps']==main_steps
            assert c['training_backward_passes']==main_steps+c.get('extra_backward_passes',0)
            assert c['training_example_uses']==config['batch_size']*c['training_backward_passes']
    bytes_=sum(x['upload_bytes']+x['download_bytes'] for x in history)+r['setup']['upload_bytes']+r['setup']['download_bytes']
    assert bytes_==r['total_application_bytes']
    backward=sum(c['training_backward_passes'] for t in history for c in t['clients'])+r['setup']['optimizer_steps']
    if config['validation_only']:assert all(t['test_accuracy'] is None for t in history)
    matches=(test_acc==r['test_accuracy'] and client==r['client_holdout_accuracy'] and personal==r['personalized_holdout_accuracy'])
    return {'directory':str(path.relative_to(ROOT)),'identity':r['identity'],'status':'passed' if matches else 'evaluation_mismatch',
      'model_file':checkpoint.name,'model_sha256':sha(checkpoint),'test_accuracy':test_acc,
      'official_test_examples':0 if config['validation_only'] else len(test),
      'client_holdout_accuracy':client,'personalized_holdout_accuracy':personal,
      'recorded_test_accuracy':r['test_accuracy'],'recorded_client_holdout_accuracy':r['client_holdout_accuracy'],
      'recorded_personalized_holdout_accuracy':r['personalized_holdout_accuracy'],
      'holdout_sizes':[len(ids) for ids in m['holdout_indices']],
      'total_application_bytes':bytes_,'total_backward_passes':backward,
      'final_model_tensors_finite':True,'per_event_work_and_payload_totals_match':True,
      'partition_complete_and_disjoint':True,'dataset_content_hash_matches':True,
      'dataset_sha256':m['dataset_sha256'],'validation_only':config['validation_only']}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data_dir',required=True)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--allow_partial',action='store_true');a=p.parse_args()
    study=ROOT/'strengthened_study'
    if not a.allow_partial:
        require_complete()
    directories=[f.parent for f in study.glob('**/runs/*/result.json')]
    for directory in directories:ensure_final_model(directory/'result.json')
    results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(verify,str(d),a.data_dir):d for d in directories}
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
            print(f'{len(results)}/{len(directories)} verified',flush=True)
    identities=[r['identity'] for r in results]
    assert len(identities)==len(set(identities)),'Duplicate configurations are not independent runs'
    mismatches=[r for r in results if r['status']!='passed']
    record={'status':('evaluation_mismatch' if mismatches else 'passed' if not a.allow_partial else 'partial_verified'),'verified_models':len(results),
      'benchmark_models':sum(not r['validation_only'] for r in results),
      'benchmark_attempts':TOTAL_ATTEMPTS,'retained_benchmark_failures':retained_failures(),
      'tuning_models':sum(r['validation_only'] for r in results),
      'method':'Independent checkpoint reload using recorded evaluation pipeline; no retraining',
      'source_sha256':sha(ROOT/'experiments/fl_strengthened_v6.py'),
      'batch_pipeline_sha256':sha(ROOT/'experiments/tensor_batches.py'),'models':results}
    fl.atomic_save(ROOT/'strengthened_build/model_verification_strict.json',record)
    fl.atomic_save(ROOT/'strengthened_build/evaluation_mismatches.json',mismatches)
    fl.atomic_save(ROOT/'strengthened_build/model_verification.json',record)
    print(json.dumps({k:v for k,v in record.items() if k!='models'},indent=2))

if __name__=='__main__':main()
