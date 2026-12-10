"""One A_N seed-17 600-update development run and its A484 comparison."""
import json,os,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];PYTHON=ROOT/'.venv/torch-gpu/bin/python'
sys.path.insert(0,str(ROOT))
from src.data_audit.e2_common import sha

CONFIG=ROOT/'configs/protocols/current/e2_n237_deeplab_development_v1.json'
REGISTRY=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
OLD=ROOT/'experiments/uav_A484_pretrain_compare_Lusxvnfp/B_geometry'


def write(path,obj):
    t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');t.replace(path)


def command(args,log):
    with log.open('x') as stream:
        print('command:',json.dumps([str(a) for a in args]),file=stream,flush=True)
        subprocess.run([str(x) for x in args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True,
          env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'})


def main(output):
    output=Path(output).resolve()
    if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must exist and be empty')
    status={'status':'preflight','scope':'A_N seed17 development; not formal E2', 'created_utc':datetime.now(timezone.utc).isoformat()}
    write(output/'status.json',status)
    try:
        config=json.loads(CONFIG.read_text());registry=json.loads(REGISTRY.read_text());old=json.loads((OLD/'update_0600/run.json').read_text())
        if registry['status']!='adopted_data_manifests' or sha(REGISTRY)!=config['data_registry_sha256']:raise ValueError('Data registry mismatch')
        a=registry['units']['A'];manifest=ROOT/a['path']
        if sha(manifest)!=a['sha256']:raise ValueError('A_N manifest hash mismatch')
        if sha(ROOT/registry['source_summary'])!=registry['source_summary_sha256']:raise ValueError('Candidate summary mismatch')
        weight=ROOT/'weights/resnet50/resnet50-0676ba61.pth';expected='0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'
        if sha(weight)!=expected or old['identity']['weights_sha256']!=expected:raise ValueError('Weight hash mismatch')
        if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():raise RuntimeError('GPU has active compute tasks')
        free=shutil.disk_usage(output).free
        if free < 1_500_000_000:raise RuntimeError('Insufficient disk for atomic checkpoint and outputs')
        oldcp=OLD/'update_0600/last.pt';oldval=OLD/'validation_0600.json';old_val=json.loads(oldval.read_text())
        if sha(oldcp)!=old['checkpoint_sha256'] or old_val['checkpoint_sha256']!=old['checkpoint_sha256'] or old_val['samples']!=71:
            raise ValueError('A484 checkpoint or validation mismatch')
        keys=['pretrained_profile','augmentation','micro_batch_size','gradient_accumulation_steps','optimizer','learning_rate','loss',
              'dice_smooth','bce_weight','dice_weight','amp_enabled','lr_scheduler','early_stopping','checkpoint_selection','seed']
        setting_differences={k:{'A_N':config.get(k),'A484':old['config'].get(k)} for k in keys if config.get(k)!=old['config'].get(k)}
        old_snapshot=ROOT/'experiments/uav_A484_pretrain_compare_Lusxvnfp/source_snapshot'
        evaluation_files=['src/data/uav_formal_v1.py','src/data/uav_data.py','src/data/preprocessing.py','src/data/nodata_v1.py',
                          'src/models/deeplabv3plus.py','src/training/segmentation_steps.py','src/training/exploratory.py',
                          'src/metrics/binary_segmentation.py']
        evaluation_match={p:sha(ROOT/p)==sha(old_snapshot/p) for p in evaluation_files}
        if not all(evaluation_match.values()):raise ValueError('A484 evaluation implementation differs from saved source snapshot')
        source_paths=[CONFIG,REGISTRY,ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json',
            ROOT/'src/training/fixed_updates.py',ROOT/'src/data/e2_training_v1.py',ROOT/'src/data/geometric_augmentation.py',
            ROOT/'scripts/training/uav_fixed_updates.py',ROOT/'scripts/training/evaluate_an237_split.py',
            ROOT/'scripts/training/evaluate_a484_split.py',Path(__file__)]+[ROOT/p for p in evaluation_files]
        source_hashes={}
        for src in source_paths:
            rel=src.relative_to(ROOT);target=output/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,target);source_hashes[str(rel)]=sha(src)
        status.update(status='training',preflight={'gpu_idle':True,'free_bytes':free,'A_N_manifest_sha256':a['sha256'],
            'weights_sha256':expected,'A484_checkpoint_sha256':old['checkpoint_sha256'],
            'A484_val_record_sha256':sha(oldval),'setting_differences':setting_differences,'evaluation_source_matches':evaluation_match,
            'git_head':subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'git_status':subprocess.check_output(['git','--no-optional-locks','status','--short'],cwd=ROOT,text=True),
            'source_sha256':source_hashes},started_utc=datetime.now(timezone.utc).isoformat())
        write(output/'status.json',status);print('START A_N',flush=True)
        command([PYTHON,'-B',ROOT/'scripts/training/uav_fixed_updates.py','--config',CONFIG,'--unit','A',
                 '--output-dir',output/'training','--stop-after-updates','600',
                 '--a-development-validation-every','100','--checkpoint-every','100'],output/'training.log')
        train=json.loads((output/'training/run.json').read_text());cp=output/'training/last.pt'
        if train['successful_updates']!=600 or train['skipped_updates']!=0 or sha(cp)!=train['checkpoint_sha256']:
            raise ValueError('Training did not finish exactly 600 verified successful updates')
        if list((output/'training').glob('*.pt'))!=[cp]:raise ValueError('Unexpected checkpoint copies')
        if train['weight_provenance']['sha256']!=expected or train['resume'] is not None:raise ValueError('Not independently initialized')
        if train['weight_provenance']['initial_model_state_sha256']!=old['weight_provenance']['initial_model_state_sha256']:
            raise ValueError('Initial state differs from A484')
        status.update(status='evaluating',successful_updates=600,checkpoint=str(cp),checkpoint_sha256=sha(cp));write(output/'status.json',status)
        for split in ('train','val'):
            command([PYTHON,'-B',ROOT/'scripts/training/evaluate_an237_split.py','--checkpoint',cp,
                     '--checkpoint-sha256',sha(cp),'--split',split,'--output',output/f'A_N_{split}.json'],output/f'A_N_{split}.log')
        command([PYTHON,'-B',ROOT/'scripts/training/evaluate_a484_split.py','--checkpoint',oldcp,
                 '--checkpoint-sha256',old['checkpoint_sha256'],'--split','train','--output',output/'A484_train.json'],output/'A484_train.log')
        curve=json.loads((output/'training/curve.json').read_text())
        if [x['updates'] for x in curve]!=[100,200,300,400,500,600]:raise ValueError('Missing expected validation observations')
        an_train=json.loads((output/'A_N_train.json').read_text());an_val=json.loads((output/'A_N_val.json').read_text())
        old_train=json.loads((output/'A484_train.json').read_text())
        if an_train['samples']!=237 or an_val['samples']!=71 or old_train['samples']!=484:raise ValueError('Evaluation split count mismatch')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(10,4));steps=[x['updates'] for x in curve]
        ax[0].plot(steps,[x['mean_train_loss'] for x in curve],label='A_N train 100-update mean')
        ax[0].plot(steps,[x['validation']['loss'] for x in curve],label='A_N validation');ax[0].set(xlabel='Successful updates',ylabel='Loss');ax[0].legend()
        ax[1].plot(steps,[x['validation']['confusion']['metrics']['iou'] for x in curve],label='A_N validation IoU');ax[1].set(xlabel='Successful updates',ylabel='IoU');ax[1].legend()
        fig.tight_layout();fig.savefig(output/'curves.png',dpi=180);plt.close(fig)
        extract=lambda z:{'loss':z['evaluation']['loss'],**z['evaluation']['confusion']['metrics']}
        result={'status':'completed','scope':status['scope'],'successful_updates':600,'checkpoint':str(cp),'checkpoint_sha256':sha(cp),
            'A_N':{'train':extract(an_train),'validation':extract(an_val)},
            'A484_600':{'train':extract(old_train),'validation':extract(old_val),'validation_reused':str(oldval)},
            'settings_shared_fields':keys,'settings_field_differences':setting_differences,'evaluation_source_matches':evaluation_match,
            'differences':['A_N 237 vs A484 484 samples; sample orders and augmentation sample indices necessarily differ',
              'A_N validation every 100 updates in-process with isolated data-loader RNG; A484 validation every 300 updates in a separate process',
              'A_N planned 600-update candidate; A484 was part of a 3000-update run, compared at its saved 600-update checkpoint',
              'A_N mixed-source data reader vs A484 formal UAV reader; both use RGB/255, ImageNet normalization and same NoData rule'],
            'curve':'training/curve.json','plot':'curves.png','test_split_read':False}
        write(output/'summary.json',result);status.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat())
        write(output/'status.json',status);print('COMPLETED',json.dumps(result,ensure_ascii=False),flush=True)
    except BaseException as e:
        status.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',status)
        print('FAILED',status['error'],flush=True);raise


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Specify an empty output directory')
    main(sys.argv[1])
