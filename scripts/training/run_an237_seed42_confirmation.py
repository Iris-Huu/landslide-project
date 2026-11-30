"""One precommitted A_N seed-42 400-update development confirmation."""
import json,os,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];PYTHON=ROOT/'.venv/torch-gpu/bin/python'
sys.path.insert(0,str(ROOT))
from src.data_audit.e2_common import sha
CONFIG=ROOT/'configs/protocols/current/e2_an237_deeplab_seed42_400_confirmation_v1.json'
REGISTRY=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
OLD=ROOT/'experiments/uav_AN237_development_gCD5GHkw'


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
    status={'status':'preflight','scope':'A_N seed42 400 updates; development confirmation, not formal E2',
            'created_utc':datetime.now(timezone.utc).isoformat()}
    write(output/'status.json',status)
    try:
        cfg=json.loads(CONFIG.read_text());registry=json.loads(REGISTRY.read_text());old=json.loads((OLD/'training/run.json').read_text())
        if registry['status']!='adopted_data_manifests' or sha(REGISTRY)!=cfg['data_registry_sha256']:raise ValueError('Registry hash mismatch')
        manifest=ROOT/registry['units']['A']['path']
        if sha(manifest)!=registry['units']['A']['sha256'] or sha(ROOT/registry['source_summary'])!=registry['source_summary_sha256']:
            raise ValueError('Adopted A_N manifest/summary hash mismatch')
        if (cfg['seed'],cfg['max_updates'],cfg['micro_batch_size'],cfg['gradient_accumulation_steps'],cfg['amp_enabled'])!=(42,400,8,1,False):
            raise ValueError('Configuration is not the precommitted confirmation')
        common=['pretrained_profile','augmentation','micro_batch_size','gradient_accumulation_steps','optimizer','learning_rate','loss',
                'dice_smooth','bce_weight','dice_weight','amp_enabled','lr_scheduler','early_stopping','checkpoint_selection']
        if any(cfg[k]!=old['config'][k] for k in common) or cfg['early_stopping'] or cfg['checkpoint_selection']!='last':
            raise ValueError('Training settings changed beyond seed/budget')
        if old['identity']['manifest_sha256']!=registry['units']['A']['sha256']:raise ValueError('Prior seed17 used another manifest')
        w=ROOT/'weights/resnet50/resnet50-0676ba61.pth';expected='0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'
        if sha(w)!=expected or old['identity']['weights_sha256']!=expected:raise ValueError('Pretrained weight hash mismatch')
        if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():raise RuntimeError('GPU has active compute tasks')
        free=shutil.disk_usage(output).free
        if free<1_500_000_000:raise RuntimeError('Insufficient disk for atomic checkpoints')
        old_curve=json.loads((OLD/'training/curve.json').read_text())
        old_points=[x for x in old_curve if x['updates'] in (200,300,400,500)]
        if [x['updates'] for x in old_points]!=[200,300,400,500]:raise ValueError('Prior seed17 development records incomplete')
        sources=[CONFIG,REGISTRY,ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json',
                 ROOT/'src/training/fixed_updates.py',ROOT/'src/data/e2_training_v1.py',ROOT/'src/data/geometric_augmentation.py',
                 ROOT/'src/data/uav_formal_v1.py',ROOT/'src/data/uav_data.py',ROOT/'src/data/preprocessing.py',ROOT/'src/data/nodata_v1.py',
                 ROOT/'src/models/deeplabv3plus.py',ROOT/'src/training/segmentation_steps.py',ROOT/'src/training/exploratory.py',
                 ROOT/'src/metrics/binary_segmentation.py',ROOT/'scripts/training/uav_fixed_updates.py',
                 ROOT/'scripts/training/evaluate_an237_split.py',Path(__file__)]
        hashes={}
        for src in sources:
            rel=src.relative_to(ROOT);target=output/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,target);hashes[str(rel)]=sha(src)
        status.update(status='training',preflight={'gpu_idle':True,'free_bytes':free,'sampling_seed':registry['sampling_seed'],
            'training_seed':cfg['seed'],'manifest_sha256':sha(manifest),'weights_sha256':expected,
            'prior_seed17_curve_sha256':sha(OLD/'training/curve.json'),'same_training_fields':common,
            'validation_precheck':'CPU and CUDA synthetic checks passed: eval restores train mode; parameters, BN buffers, torch CPU/CUDA, numpy and Python RNG unchanged; deterministic cursor/sampling/augmentation unchanged; validation DataLoader has dedicated generator',
            'git_head':subprocess.check_output(['git','--no-optional-locks','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'source_sha256':hashes},started_utc=datetime.now(timezone.utc).isoformat())
        write(output/'status.json',status);print('START A_N seed42 400',flush=True)
        command([PYTHON,'-B',ROOT/'scripts/training/uav_fixed_updates.py','--config',CONFIG,'--unit','A',
                 '--output-dir',output/'training','--stop-after-updates','400',
                 '--a-development-validation-every','100','--checkpoint-every','100'],output/'training.log')
        train=json.loads((output/'training/run.json').read_text());cp=output/'training/last.pt'
        if train['successful_updates']!=400 or train['skipped_updates']!=0 or sha(cp)!=train['checkpoint_sha256']:
            raise ValueError('Training did not finish exactly 400 verified updates')
        if list((output/'training').glob('*.pt'))!=[cp]:raise ValueError('Unexpected checkpoint copies')
        if train['weight_provenance']['sha256']!=expected or train['resume'] is not None:raise ValueError('Not independently initialized')
        status.update(status='evaluating',successful_updates=400,checkpoint=str(cp),checkpoint_sha256=sha(cp));write(output/'status.json',status)
        for split in ('train','val'):
            command([PYTHON,'-B',ROOT/'scripts/training/evaluate_an237_split.py','--checkpoint',cp,
                     '--checkpoint-sha256',sha(cp),'--split',split,'--expected-updates','400','--output',output/f'A_N_{split}.json'],output/f'A_N_{split}.log')
        curve=json.loads((output/'training/curve.json').read_text())
        if [x['updates'] for x in curve]!=[100,200,300,400]:raise ValueError('Missing expected validation observations')
        t=json.loads((output/'A_N_train.json').read_text());v=json.loads((output/'A_N_val.json').read_text())
        if t['samples']!=237 or v['samples']!=71:raise ValueError('Evaluation split count mismatch')
        if v['evaluation']['confusion']!=curve[-1]['validation']['confusion']:raise ValueError('Final validation differs from recorded curve')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(10,4));steps=[x['updates'] for x in curve]
        ax[0].plot(steps,[x['mean_train_loss'] for x in curve],label='seed42 train window mean')
        ax[0].plot(steps,[x['validation']['loss'] for x in curve],label='seed42 validation')
        ax[0].set(xlabel='Successful updates',ylabel='Loss');ax[0].legend()
        ax[1].plot(steps,[x['validation']['confusion']['metrics']['iou'] for x in curve],label='seed42 confirmation')
        ax[1].plot([x['updates'] for x in old_points],[x['validation']['confusion']['metrics']['iou'] for x in old_points],label='seed17 development',linestyle='--')
        ax[1].set(xlabel='Successful updates',ylabel='Validation IoU');ax[1].legend()
        fig.tight_layout();fig.savefig(output/'curves.png',dpi=180);plt.close(fig)
        extract=lambda z:{'loss':z['evaluation']['loss'],**z['evaluation']['confusion']['metrics']}
        result={'status':'completed','scope':status['scope'],'successful_updates':400,'checkpoint':str(cp),'checkpoint_sha256':sha(cp),
                'train':extract(t),'validation':extract(v),'prior_seed17_development_curve':str(OLD/'training/curve.json'),
                'prior_seed17_development_curve_sha256':sha(OLD/'training/curve.json'),
                'prior_seed17_not_independent_400_run':True,'curve':'training/curve.json','plot':'curves.png','test_split_read':False}
        write(output/'summary.json',result);status.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat())
        write(output/'status.json',status);print('COMPLETED',json.dumps(result,ensure_ascii=False),flush=True)
    except BaseException as e:
        status.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',status)
        print('FAILED',status['error'],flush=True);raise


if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Specify an empty output directory')
    main(sys.argv[1])
