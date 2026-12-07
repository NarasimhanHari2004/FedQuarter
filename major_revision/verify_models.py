"""Reload compact measured models and audit application payload ledgers."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];REV=ROOT/'major_revision'
sys.path.insert(0,str(REV/'experiments'))
import fl_review_v8 as fl
def read(p):return json.loads(p.read_text())
def audit(m,r,h):
    dim=m['parameter_count'];c=m['config'];up=r['setup']['upload_bytes'];down=r['setup']['download_bytes']
    if c['method']=='proposed':
        n=len(r['setup']['clients']);assert up==32*n and down==(24+4*dim+8)*n
    for e in h:
        assert e['upload_bytes']==sum(x['upload_bytes'] for x in e['clients'])
        assert e['download_bytes']==sum(x['download_bytes'] for x in e['clients'])
        for x in e['clients']:
            q=x['selected_coordinates'];u=x['upload_bytes'];d=x['download_bytes']
            if c['wire_precision']=='float16':assert u==d==24+2*dim
            elif c['method']=='feddst' and c['cached_masks']:
                assert u in [24+4*q,24+4*q+(dim+7)//8]
                assert d in [24+4*q,24+4*q+(dim+7)//8]
            else:
                assert d==24+4*dim
                expected=24+4*dim if c['method'] in ['fedavg','fedprox'] else (32 if c['method']=='proposed' else 24)+8*q
                assert u==expected,(u,expected,c['method'])
        up+=e['upload_bytes'];down+=e['download_bytes']
    assert up+down==r['total_application_bytes'];return {'upload_bytes':up,'download_bytes':down,'total':up+down}
def main():
    p=argparse.ArgumentParser();p.add_argument('--data_dir',type=Path,required=True);p.add_argument('--stages',nargs='+',default=['tune','main','diagnostics','mechanism','availability','scale_tune','scale_main']);a=p.parse_args()
    out=REV/'verification';out.mkdir(exist_ok=True);report=read(out/'models.json') if (out/'models.json').exists() else []
    known={r['identity'] for r in report};cache={};torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for stage in a.stages:
        index=REV/stage/'index.json'
        if not index.exists():continue
        for r in read(index):
            if r['status']!='completed' or r['identity'] in known:continue
            folder=next((REV/stage/'runs').glob('*_'+r['identity'][:16]));m=read(folder/'manifest.json');h=read(folder/'rounds.json');c=m['config']
            assert hashlib.sha256(Path(fl.__file__).read_bytes()).hexdigest()==m['source_sha256']
            assert len(h)==c['comm_rounds'];ledger=audit(m,r,h)
            args=fl.parser().parse_args(['--method',c['method']])
            for k,v in c.items():setattr(args,k,v)
            args.data_dir=str(a.data_dir.resolve())
            if c['dataset'] not in cache:cache[c['dataset']]=fl.load_data(args)
            train,heldout,test,nc,ch,sz=cache[c['dataset']]
            model=fl.get_model(c['model'],nc,ch,sz)
            path=folder/'final_model.npz'
            with np.load(path,allow_pickle=False) as saved:
                assert str(saved['identity'])==r['identity'];vector=torch.from_numpy(saved['global_vector'].copy())
            assert vector.numel()==m['parameter_count'] and torch.isfinite(vector).all()
            row={'stage':stage,'identity':r['identity'],'job':r['job'],'ledger':ledger,'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            if c['validation_only']:
                scores=[fl.evaluate(model,vector,fl.Subset(heldout,ids)) if ids else None for ids in m['holdout_indices']]
                sizes=list(map(len,m['holdout_indices']));record=r['client_holdout_accuracy']
                differences=[round((x-y)*n) for x,y,n in zip(scores,record,sizes) if n]
                row.update(kind='validation_holdout',correct_count_differences=differences,exact=all(v==0 for v in differences),test_evaluated=False)
            else:
                actual=fl.evaluate(model,vector,test);difference=round((actual-r['test_accuracy'])*len(test))
                row.update(kind='test',recorded_accuracy=r['test_accuracy'],replayed_accuracy=actual,
                           correct_count_difference=difference,exact=difference==0,test_evaluated=True)
            report.append(row);known.add(row['identity']);fl.atomic_save(out/'models.json',report)
            print(json.dumps({'stage':stage,'identity':row['identity'],'exact':row['exact']}),flush=True)
    print(json.dumps({'verified':len(report),'exact':sum(x['exact'] for x in report)}),flush=True)
if __name__=='__main__':main()

