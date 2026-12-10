"""Reuse seed42 confirmation; sequentially train seed17/123 with frozen 400 updates."""
import json,os,shutil,statistics,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];PYTHON=ROOT/'.venv/torch-gpu/bin/python'
sys.path.insert(0,str(ROOT))
from src.data_audit.e2_common import sha
CONFIG=ROOT/'configs/protocols/current/e2_n237_deeplab_formal_v1.json'
REGISTRY=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
OLD=ROOT/'experiments/uav_AN237_seed42_400_qZQk3caH'


def write(path,obj):
    t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');t.replace(path)


def idle():
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip()
    if processes:raise RuntimeError('GPU has active compute tasks: '+processes)


def command(args,log):
    idle()
    with log.open('x') as stream:
        print('command:',json.dumps([str(a) for a in args]),file=stream,flush=True)
        subprocess.run([str(x) for x in args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True,
          env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'})


def main(output):
    output=Path(output).resolve()
    if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must exist and be empty')
    status={'status':'preflight','scope':'A_N fixed 400, three seeds; validation is development domain, not independent test',
            'created_utc':datetime.now(timezone.utc).isoformat()}
    write(output/'status.json',status)
    try:
        cfg=json.loads(CONFIG.read_text());registry=json.loads(REGISTRY.read_text());prior=json.loads((OLD/'training/run.json').read_text())
        if registry['status']!='adopted_data_manifests' or sha(REGISTRY)!=cfg['data_registry_sha256']:raise ValueError('Registry hash mismatch')
        manifest=ROOT/registry['units']['A']['path']
        if sha(manifest)!=registry['units']['A']['sha256'] or sha(ROOT/registry['source_summary'])!=registry['source_summary_sha256']:
            raise ValueError('Adopted A_N manifest/summary hash mismatch')
        if (cfg['training_seeds'],cfg['sampling_seed'],cfg['max_updates'],cfg['micro_batch_size'],cfg['gradient_accumulation_steps'],cfg['amp_enabled'])!=([17,42,123],17,400,8,1,False):
            raise ValueError('Unexpected frozen training protocol')
        if cfg['early_stopping'] or cfg['checkpoint_selection']!='last' or cfg['learning_rate']!=0.0001:raise ValueError('Unexpected stopping or LR')
        shared=['pretrained_profile','augmentation','micro_batch_size','gradient_accumulation_steps','optimizer','learning_rate','loss',
                'dice_smooth','bce_weight','dice_weight','amp_enabled','lr_scheduler','early_stopping','checkpoint_selection','max_updates']
        differences={k:{'frozen':cfg.get(k),'seed42':prior['config'].get(k)} for k in shared if cfg.get(k)!=prior['config'].get(k)}
        if differences:raise ValueError('seed42 substantial settings differ: '+json.dumps(differences,ensure_ascii=False))
        cp42=OLD/'training/last.pt';sum42=json.loads((OLD/'summary.json').read_text())
        if not cp42.is_file() or sha(cp42)!=prior['checkpoint_sha256'] or sha(cp42)!=sum42['checkpoint_sha256']:
            raise ValueError('seed42 checkpoint missing or hash mismatch')
        if (prior['successful_updates'],prior['skipped_updates'],prior['training_seed'],prior['sampling_seed'],prior['resume'])!=(400,0,42,17,None):
            raise ValueError('seed42 was not independently initialized at fixed 400 updates')
        if prior['identity']['manifest_sha256']!=sha(manifest):raise ValueError('seed42 training manifest mismatch')
        weight=ROOT/'weights/resnet50/resnet50-0676ba61.pth';expected='0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'
        if sha(weight)!=expected or prior['identity']['weights_sha256']!=expected:raise ValueError('Weight hash mismatch')
        if not prior['weight_provenance'].get('all_encoder_values_match'):raise ValueError('seed42 actual pretrained load not verified')
        if prior['checkpoint_config']['checkpoint_selection']!='last':raise ValueError('seed42 did not use last checkpoint')
        for split,n in [('train',237),('val',71)]:
            d=json.loads((OLD/f'A_N_{split}.json').read_text())
            if d['samples']!=n or d['checkpoint_sha256']!=sha(cp42) or d['augmentation']!='none':
                raise ValueError('seed42 evaluation does not match checkpoint')
        idle();free=shutil.disk_usage(output).free
        if free<2_000_000_000:raise RuntimeError('Insufficient disk for two runs with atomic checkpoints')
        source_paths=[CONFIG,REGISTRY,ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json',
            ROOT/'src/training/fixed_updates.py',ROOT/'src/data/e2_training_v1.py',ROOT/'src/data/geometric_augmentation.py',
            ROOT/'src/data/uav_formal_v1.py',ROOT/'src/data/uav_data.py',ROOT/'src/data/preprocessing.py',ROOT/'src/data/nodata_v1.py',
            ROOT/'src/models/deeplabv3plus.py',ROOT/'src/training/segmentation_steps.py',ROOT/'src/training/exploratory.py',
            ROOT/'src/metrics/binary_segmentation.py',ROOT/'src/metrics/checkpoint_evaluation.py',ROOT/'src/data_audit/e2_common.py',
            ROOT/'scripts/training/uav_a_v1.py',ROOT/'scripts/training/uav_fixed_updates.py',
            ROOT/'scripts/training/evaluate_an237_split.py',Path(__file__)]
        hashes={}
        for p in source_paths:
            rel=p.relative_to(ROOT);target=output/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,target);hashes[str(rel)]=sha(p)
        status.update(status='running',preflight={'gpu_idle':True,'free_bytes':free,'sampling_seed':17,
            'manifest_sha256':sha(manifest),'weights_sha256':expected,'seed42_checkpoint_sha256':sha(cp42),
            'seed42_reused':True,'seed42_development_participant':True,'shared_settings_match':True,
            'validation_difference':'seed42 observed validation every 100 updates; verification showed eval does not change train mode, parameters, BN or train RNG; new formal runs do not validate during training',
            'git_head':subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'source_sha256':hashes},runs={'42':{'status':'reused','checkpoint':str(cp42)}},started_utc=datetime.now(timezone.utc).isoformat())
        write(output/'status.json',status)
        results={'42':{'source':'reused_development_confirmation','checkpoint':str(cp42),'checkpoint_sha256':sha(cp42),
                       'train':sum42['train'],'validation':sum42['validation']}}
        for seed in (17,123):
            for path,digest in hashes.items():
                if sha(ROOT/path)!=digest:raise ValueError('Source/config changed during run: '+path)
            folder=output/f'seed{seed}';folder.mkdir();status['runs'][str(seed)]={'status':'training'};write(output/'status.json',status)
            print('START seed',seed,flush=True)
            command([PYTHON,'-B',ROOT/'scripts/training/uav_fixed_updates.py','--config',CONFIG,'--unit','A','--seed',str(seed),
                     '--output-dir',folder/'training','--stop-after-updates','400','--checkpoint-every','100'],folder/'training.log')
            run=json.loads((folder/'training/run.json').read_text());checkpoint=folder/'training/last.pt'
            if (run['successful_updates'],run['skipped_updates'],run['training_seed'],run['sampling_seed'],run['resume'])!=(400,0,seed,17,None):
                raise ValueError('Unexpected training count, seed, or initialization')
            if sha(checkpoint)!=run['checkpoint_sha256'] or run['weight_provenance']['sha256']!=expected:
                raise ValueError('Checkpoint or pretrained weight mismatch')
            if list((folder/'training').glob('*.pt'))!=[checkpoint]:raise ValueError('Unexpected checkpoint copies')
            if any('A_development_validation' in h for h in run['history']):raise ValueError('Unexpected in-training validation')
            status['runs'][str(seed)].update(status='evaluating',successful_updates=400,checkpoint=str(checkpoint));write(output/'status.json',status)
            for split in ('train','val'):
                command([PYTHON,'-B',ROOT/'scripts/training/evaluate_an237_split.py','--checkpoint',checkpoint,
                         '--checkpoint-sha256',sha(checkpoint),'--split',split,'--expected-updates','400',
                         '--output',folder/f'{split}.json'],folder/f'{split}.log')
            train=json.loads((folder/'train.json').read_text());val=json.loads((folder/'val.json').read_text())
            if train['samples']!=237 or val['samples']!=71 or train['augmentation']!='none' or val['augmentation']!='none':
                raise ValueError('Incorrect evaluation split or augmentation')
            extract=lambda z:{'loss':z['evaluation']['loss'],**z['evaluation']['confusion']['metrics']}
            results[str(seed)]={'source':'new_independent_fixed400','checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
                                'train':extract(train),'validation':extract(val)}
            status['runs'][str(seed)].update(status='completed');write(output/'status.json',status)
            print('COMPLETED seed',seed,flush=True)
        summary={}
        for split in ('train','validation'):
            summary[split]={}
            for metric in ('iou','f1','precision','recall','loss'):
                vals=[results[str(seed)][split][metric] for seed in (17,42,123)]
                summary[split][metric]={'mean':statistics.mean(vals),'seed_sample_sd':statistics.stdev(vals),'values':vals}
        result={'status':'completed','scope':status['scope'],'frozen_config':str(CONFIG),'config_sha256':sha(CONFIG),
                'seed42_used_for_hyperparameter_development':True,'seed42_reused_without_retraining':True,
                'validation_interval_difference':'seed42 observed every100 without affecting training; seed17/123 did not validate during training',
                'seeds':[17,42,123],'results':results,'seed_summary':summary,'test_split_read':False,
                'limitation':'71-tile validation is development-domain evaluation, not independent test generalization; shared budget not claimed optimal'}
        write(output/'summary.json',result);status.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat())
        write(output/'status.json',status);print('COMPLETED',json.dumps(result,ensure_ascii=False),flush=True)
    except BaseException as e:
        status.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',status)
        print('FAILED',status['error'],flush=True);raise


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Specify an empty output directory')
    main(sys.argv[1])
