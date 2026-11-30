"""Run two sequential A484 experiments in resumable 300-update segments."""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PYTHON=ROOT/'.venv/torch-gpu/bin/python'
CONFIGS={'A_noaug':ROOT/'configs/protocols/current/uav_a_resnet50_fixed_updates_noaug_candidate_v1.json',
         'B_geometry':ROOT/'configs/protocols/current/uav_a_resnet50_fixed_updates_geometry_candidate_v1.json'}
MANIFEST=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
WEIGHTS=ROOT/'weights/resnet50/resnet50-0676ba61.pth'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


def idle_gpu():
    command=['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits']
    processes=subprocess.check_output(command,text=True).strip()
    if processes:raise RuntimeError('GPU has active compute processes: '+processes)


def write_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temporary.replace(path)


def run_command(command,log):
    idle_gpu()
    with log.open('x') as stream:
        print('command:',json.dumps([str(x) for x in command]),file=stream,flush=True)
        subprocess.run([str(x) for x in command],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True,
                       env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
                            'PYTHONUNBUFFERED':'1'})


def main(output):
    output=Path(output).resolve()
    if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must already exist and be empty')
    status={'status':'preflight','scope':'A484 single-seed diagnostic; 3000 updates is a candidate budget',
            'created_utc':datetime.now(timezone.utc).isoformat(),'output':str(output),'experiments':{}}
    write_json(output/'status.json',status)
    try:
        configs={k:json.loads(p.read_text()) for k,p in CONFIGS.items()}
        a=dict(configs['A_noaug']);b=dict(configs['B_geometry'])
        aug_a=a.pop('augmentation');aug_b=b.pop('augmentation')
        if a!=b or aug_a!={'enabled':False} or aug_b.get('enabled') is not True:raise ValueError('Unexpected configuration difference')
        if (a['seed'],a['max_updates'],a['micro_batch_size'],a['gradient_accumulation_steps'],a['amp_enabled'])!=(17,3000,8,1,False):
            raise ValueError('Configuration is not the requested setup')
        if (a['learning_rate'],a['optimizer'],a['loss'],a['early_stopping'],a['checkpoint_selection'])!=(0.0001,'Adam','BCE + batch-pooled soft Dice',False,'last'):
            raise ValueError('Unsupported optimization or selection')
        expected_weight='0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'
        expected_manifest='8788ed446d7c2e9573ce1e9e8b77bff8a26eae4c0763d4eea7698889210c45ba'
        if sha(WEIGHTS)!=expected_weight or sha(MANIFEST)!=expected_manifest:raise ValueError('Weight or manifest SHA mismatch')
        with MANIFEST.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        counts={split:sum(r['split_v1']==split for r in rows) for split in ('train','val')}
        if counts!={'train':484,'val':71}:raise ValueError('Unexpected train/validation counts')
        for row in rows:
            if row['split_v1'] in ('train','val'):
                for kind in ('img','mask'):
                    path=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m'/kind/row['filename']
                    if not path.is_file():raise FileNotFoundError(path)
        idle_gpu()
        available=shutil.disk_usage(output).free
        # Twenty checkpoints of about 321 MB each, plus model and plotting overhead.
        if available < 7_500_000_000:raise RuntimeError(f'Insufficient free disk for 20 checkpoints: {available}')
        snapshot=output/'source_snapshot';snapshot.mkdir()
        files=[]
        for sub in ('src/data','src/models','src/training','src/metrics','src/data_audit'):
            files.extend(sorted((ROOT/sub).glob('*.py')))
        files.extend([Path(__file__),ROOT/'scripts/training/uav_a_v1.py',ROOT/'scripts/training/uav_fixed_updates.py',
                      ROOT/'scripts/training/evaluate_a484_split.py',*CONFIGS.values(),
                      ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json',MANIFEST,
                      MANIFEST.with_suffix('.json')])
        hashes={}
        for path in files:
            rel=path.relative_to(ROOT);target=snapshot/rel;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target);hashes[str(rel)]=sha(path)
        git_head=subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        git_status=subprocess.check_output(['git','--no-optional-locks','status','--short','--untracked-files=all'],cwd=ROOT,text=True)
        (snapshot/'git_diff.patch').write_text(subprocess.check_output(['git','--no-optional-locks','diff','--binary'],cwd=ROOT,text=True))
        status.update(status='running',preflight={'gpu_idle':True,'free_bytes':available,'split_counts':counts,
            'manifest_sha256':expected_manifest,'weight_sha256':expected_weight,'config_diff':'augmentation only',
            'git_head':git_head,'git_status':git_status,'source_sha256':hashes},started_utc=datetime.now(timezone.utc).isoformat())
        write_json(output/'status.json',status)
        progress={}
        for name,cfg in CONFIGS.items():
            folder=output/name;folder.mkdir();resume=None;series=[]
            status['experiments'][name]={'status':'running','start_utc':datetime.now(timezone.utc).isoformat(),'updates':0}
            write_json(output/'status.json',status)
            print(f'START {name}',flush=True)
            for step in range(300,3001,300):
                for rel,digest in hashes.items():
                    if sha(ROOT/rel)!=digest:raise ValueError('Source/config changed during run: '+rel)
                stage=folder/f'update_{step:04d}';trainlog=folder/f'train_{step:04d}.log'
                command=[PYTHON,'-B',ROOT/'scripts/training/uav_fixed_updates.py','--config',cfg,
                         '--output-dir',stage,'--stop-after-updates',str(step)]
                if resume:command.extend(['--resume',resume])
                run_command(command,trainlog)
                train=json.loads((stage/'run.json').read_text())
                if train['successful_updates']!=step or train['skipped_updates']!=0:
                    raise ValueError('Unexpected update count or FP32 skip')
                if name=='B_geometry':
                    reference=json.loads((output/'A_noaug'/f'update_{step:04d}'/'run.json').read_text())
                    if train['weight_provenance']['initial_model_state_sha256'] != reference['weight_provenance']['initial_model_state_sha256']:
                        raise ValueError('Initial model states differ')
                    sample_ids=lambda hist:[[(s['epoch'],s['index'],s['filename']) for s in h['samples']] for h in hist]
                    if sample_ids(train['history'])!=sample_ids(reference['history']):
                        raise ValueError('Training sample orders differ')
                last=stage/'last.pt'
                if sha(last)!=train['checkpoint_sha256']:raise ValueError('Saved checkpoint hash mismatch')
                previous=step-300
                window=[e['loss'] for e in train['history'] if e['step_executed'] and previous < e['successful_updates'] <= step]
                if len(window)!=300:raise ValueError('Unexpected training loss count')
                validation=folder/f'validation_{step:04d}.json'
                run_command([PYTHON,'-B',ROOT/'scripts/training/evaluate_a484_split.py','--checkpoint',last,
                             '--checkpoint-sha256',train['checkpoint_sha256'],'--split','val','--output',validation],
                            folder/f'validation_{step:04d}.log')
                val=json.loads(validation.read_text())
                if val['successful_updates']!=step or val['samples']!=71:raise ValueError('Invalid validation result')
                observation={'updates':step,'mean_train_loss':sum(window)/len(window),
                             'validation_loss':val['evaluation']['loss'],
                             'validation':val['evaluation']['confusion']['metrics'],
                             'checkpoint_sha256':train['checkpoint_sha256']}
                series.append(observation);write_json(folder/'curve.json',series)
                exp=status['experiments'][name];exp.update(updates=step,last_checkpoint=str(last),last_sha256=train['checkpoint_sha256'])
                write_json(output/'status.json',status)
                print('PROGRESS',name,json.dumps(observation,ensure_ascii=False),flush=True)
                resume=last
            train_eval=folder/'final_train.json'
            run_command([PYTHON,'-B',ROOT/'scripts/training/evaluate_a484_split.py','--checkpoint',resume,
                         '--checkpoint-sha256',sha(resume),'--split','train','--output',train_eval],folder/'final_train.log')
            final_train=json.loads(train_eval.read_text());final_val=json.loads((folder/'validation_3000.json').read_text())
            progress[name]={'curve':series,'train':final_train,'validation':final_val}
            status['experiments'][name].update(status='completed',end_utc=datetime.now(timezone.utc).isoformat())
            write_json(output/'status.json',status)
        run_a=json.loads((output/'A_noaug/update_3000/run.json').read_text())
        run_b=json.loads((output/'B_geometry/update_3000/run.json').read_text())
        init_a=run_a['weight_provenance']['initial_model_state_sha256'];init_b=run_b['weight_provenance']['initial_model_state_sha256']
        if init_a!=init_b:raise ValueError('Initial model states differ')
        hist_a=run_a['history'];hist_b=run_b['history']
        order=lambda h:[[(s['epoch'],s['index'],s['filename']) for s in x['samples']] for x in h]
        if order(hist_a)!=order(hist_b):raise ValueError('Training sample orders differ')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for name,values in progress.items():
            curve=values['curve'];steps=[r['updates'] for r in curve]
            axes[0].plot(steps,[r['mean_train_loss'] for r in curve],label=name+' train')
            axes[0].plot(steps,[r['validation_loss'] for r in curve],linestyle='--',label=name+' val')
            axes[1].plot(steps,[r['validation']['iou'] for r in curve],label=name)
        axes[0].set(xlabel='Successful optimizer updates',ylabel='Loss');axes[0].legend()
        axes[1].set(xlabel='Successful optimizer updates',ylabel='Validation landslide IoU');axes[1].legend()
        fig.tight_layout();fig.savefig(output/'training_curves.png',dpi=180);plt.close(fig)
        results={}
        for name,value in progress.items():
            train=value['train']['evaluation']['confusion']['metrics'];val=value['validation']['evaluation']['confusion']['metrics']
            results[name]={'train':train,'validation':val,'train_minus_validation_iou':train['iou']-val['iou'],
                           'last_checkpoint':value['train']['checkpoint'],'last_sha256':value['train']['checkpoint_sha256']}
        final={'status':'completed','scope':status['scope'],'initial_model_state_sha256':init_a,
               'initialization_identical':True,'training_order_identical':True,'results':results,
               'curves':'training_curves.png','test_split_read':False}
        write_json(output/'summary.json',final)
        status.update(status='completed',completed_utc=datetime.now(timezone.utc).isoformat(),summary=str(output/'summary.json'))
        write_json(output/'status.json',status)
        print('COMPLETED',json.dumps(final,ensure_ascii=False),flush=True)
    except BaseException as exc:
        status.update(status='failed',error=f'{type(exc).__name__}: {exc}',failed_utc=datetime.now(timezone.utc).isoformat())
        write_json(output/'status.json',status)
        print('FAILED',status['error'],flush=True)
        raise


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Specify an empty output directory')
    main(sys.argv[1])
