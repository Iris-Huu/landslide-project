"""One seed A_N SegFormer fixed-update development run; no formal test access."""
import json,os,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.data_audit.e2_common import sha
CONFIG=ROOT/'configs/protocols/current/e2_an237_segformer_seed17_dev400_v1.json'
PROFILE=ROOT/'configs/protocols/current/segformer_mit_b2_imagenet_v1.json'
REGISTRY=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
SPLIT=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
WEIGHT=ROOT/'weights/mit_b2/model.safetensors';PYTHON=ROOT/'.venv/torch-gpu/bin/python'

def write(path,obj):
 tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def idle():
 good=0;last=0
 while good<3:
  x=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
  if len(x)!=1:raise RuntimeError('Expected exactly one GPU')
  mem,util=map(int,x[0].split(','));ps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip()
  good=good+1 if mem<512 and util<10 and not ps else 0
  if time.monotonic()-last>60:print('GPU_WAIT',json.dumps({'memory_mib':mem,'utilization_percent':util,'processes':ps}),flush=True);last=time.monotonic()
  if good<3:time.sleep(5)

def command(args,log):
 with log.open('x') as f:
  print('command:',json.dumps([str(x) for x in args]),file=f,flush=True)
  subprocess.run([str(x) for x in args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,
     env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'})

def main(output,config_path=CONFIG):
 config_path=Path(config_path).resolve()
 output=Path(output).resolve()
 if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must exist and be empty')
 state={'status':'preflight','scope':'A_N SegFormer single-seed fixed-update development; no formal test','created_utc':datetime.now(timezone.utc).isoformat()};write(output/'status.json',state)
 try:
  cfg=json.loads(config_path.read_text());profile=json.loads(PROFILE.read_text());reg=json.loads(REGISTRY.read_text());seed=cfg['seed'];updates=cfg['max_updates']
  if (seed,updates) not in ((17,400),(42,300)) or (cfg['architecture'],cfg['training_seeds'],cfg['micro_batch_size'],cfg['gradient_accumulation_steps'],cfg['amp_enabled'],cfg['learning_rate'])!=('segformer',[seed],8,1,False,0.0001):raise ValueError('Unexpected development settings')
  priorcfg=json.loads(CONFIG.read_text());allowed={'scope','budget_status','seed','training_seeds','max_updates'}
  if any(cfg.get(k)!=priorcfg.get(k) for k in set(cfg)|set(priorcfg) if k not in allowed):raise ValueError('Settings differ from seed17 development')
  if seed==42:
   old=json.loads((ROOT/'experiments/uav_AN237_segformer_seed17_dev400_SRPhbmVf/training/run.json').read_text())
   if old['status']!='completed' or old['successful_updates']!=400:raise ValueError('Seed17 development is incomplete')
   for name,h in old['identity']['source_sha256'].items():
    if sha(ROOT/name)!=h:raise ValueError('Training source differs from seed17: '+name)
  if cfg['early_stopping'] or cfg['checkpoint_selection']!='last' or cfg['lr_scheduler'] is not None:raise ValueError('Unexpected stopping/checkpoint/scheduler')
  if sha(REGISTRY)!=cfg['data_registry_sha256'] or reg['status']!='adopted_data_manifests':raise ValueError('Registry hash mismatch')
  manifest=ROOT/reg['units']['A']['path']
  if sha(manifest)!=reg['units']['A']['sha256'] or sha(manifest)!='126ca3cf4e7c2f2cf4d6d60791279409850840ba8b6abcf743cf1af8d432b8d7':raise ValueError('A_N manifest mismatch')
  if sha(SPLIT)!='8788ed446d7c2e9573ce1e9e8b77bff8a26eae4c0763d4eea7698889210c45ba':raise ValueError('Frozen A validation manifest mismatch')
  if sha(WEIGHT)!=profile['weights']['sha256'] or sha(WEIGHT)!='ab18b54f81748427bae1183160822903470bcca0e3121944c0d185b4b1816a95':raise ValueError('ImageNet encoder hash mismatch')
  smoke=json.loads((ROOT/'experiments/segformer_n237_pretrained_smoke_7FikGiS5/run.json').read_text())
  if smoke['status']!='completed' or not smoke['initialization']['encoder']['all_encoder_values_match'] or not smoke['generic_evaluation']['parameters_and_buffers_unchanged']:raise ValueError('Pretrained smoke not verified')
  if shutil.disk_usage(output).free<2_000_000_000:raise RuntimeError('Insufficient disk space')
  source=[config_path,PROFILE,REGISTRY,ROOT/'src/training/fixed_updates.py',ROOT/'src/data/e2_training_v1.py',ROOT/'src/data/uav_formal_v1.py',ROOT/'src/data/geometric_augmentation.py',ROOT/'src/data/preprocessing.py',ROOT/'src/data/nodata_v1.py',ROOT/'src/data/uav_data.py',ROOT/'src/models/segformer.py',ROOT/'src/models/deeplabv3plus.py',ROOT/'src/training/segmentation_steps.py',ROOT/'src/training/exploratory.py',ROOT/'src/metrics/checkpoint_evaluation.py',ROOT/'src/metrics/binary_segmentation.py',ROOT/'src/data_audit/e2_common.py',ROOT/'scripts/training/uav_a_v1.py',ROOT/'scripts/training/uav_fixed_updates.py',ROOT/'scripts/training/evaluate_an237_split.py',Path(__file__)]
  hashes={}
  for p in source:
   rel=p.relative_to(ROOT);target=output/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target);hashes[str(rel)]=sha(p)
  state.update(status='waiting_for_gpu',preflight={'config_sha256':sha(config_path),'weights_sha256':sha(WEIGHT),'manifest_sha256':sha(manifest),
        'validation_manifest_sha256':sha(SPLIT),'gpu':'wait for idle before start','free_bytes':shutil.disk_usage(output).free,
        'source_sha256':hashes,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()});write(output/'status.json',state)
  idle()
  for name,h in hashes.items():
   if sha(ROOT/name)!=h:raise ValueError('Source/config changed before start: '+name)
  state['status']='training';write(output/'status.json',state);print('TRAIN_START',flush=True)
  command([PYTHON,'-B',ROOT/'scripts/training/uav_fixed_updates.py','--config',config_path,'--unit','A','--seed',str(seed),
           '--output-dir',output/'training','--stop-after-updates',str(updates),'--checkpoint-every','100','--a-development-validation-every','100'],output/'training.log')
  run=json.loads((output/'training/run.json').read_text());checkpoint=output/'training/last.pt'
  if (run['status'],run['successful_updates'],run['skipped_updates'],run['training_seed'],run['resume'])!=('completed',updates,0,seed,None):raise ValueError('Unexpected training state')
  if run['checkpoint_config']['model']!='SMP Segformer' or run['identity']['manifest_sha256']!=sha(manifest) or run['weight_provenance']['sha256']!=sha(WEIGHT) or not run['weight_provenance']['all_encoder_values_match'] or sha(checkpoint)!=run['checkpoint_sha256']:raise ValueError('Model, checkpoint or pretrained provenance mismatch')
  if list((output/'training').glob('*.pt'))!=[checkpoint]:raise ValueError('Unexpected checkpoint copies')
  curve=json.loads((output/'training/curve.json').read_text())
  if [r['updates'] for r in curve]!=list(range(100,updates+1,100)):raise ValueError('Missing development observations')
  observed=[h for h in run['history'] if 'validation_safety' in h]
  if len(observed)!=updates//100 or not all(all(x['validation_safety'].values()) for x in observed):raise ValueError('Validation state safety check failed')
  state.update(status='evaluating',successful_updates=updates,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint));write(output/'status.json',state)
  for split in ('train','val'):
   command([PYTHON,'-B',ROOT/'scripts/training/evaluate_an237_split.py','--checkpoint',checkpoint,'--checkpoint-sha256',sha(checkpoint),
            '--split',split,'--expected-updates',str(updates),'--output',output/f'{split}.json'],output/f'{split}.log')
  t=json.loads((output/'train.json').read_text());v=json.loads((output/'val.json').read_text())
  if t['samples']!=237 or v['samples']!=71 or t['augmentation']!='none' or v['augmentation']!='none':raise ValueError('Unexpected evaluation split')
  if v['evaluation']['confusion']!=curve[-1]['validation']['confusion']:raise ValueError('Final validation and final-step observation disagree')
  import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
  xs=[r['updates'] for r in curve];fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].plot(xs,[r['mean_train_loss'] for r in curve],label='train window');axs[0].plot(xs,[r['validation']['loss'] for r in curve],label='validation');axs[0].set(xlabel='successful updates',ylabel='loss');axs[0].legend();axs[1].plot(xs,[r['validation']['confusion']['metrics']['iou'] for r in curve],marker='o');axs[1].set(xlabel='successful updates',ylabel='validation IoU');fig.tight_layout();fig.savefig(output/'curve.png',dpi=140);plt.close(fig)
  extract=lambda z:{'loss':z['evaluation']['loss'],**z['evaluation']['confusion']['metrics']}
  write(output/'summary.json',{'status':'completed','scope':state['scope'],'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
       'pretrained_sha256':sha(WEIGHT),'successful_updates':updates,'training_seed':seed,'train':extract(t),'validation':extract(v),'curve':curve,
       'validation_safety':[h['validation_safety'] for h in observed],'test_access':False,'budget_status':cfg['budget_status']})
  state.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',state);print('ALL_COMPLETED',flush=True)
 except BaseException as e:
  state.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',state);print('FAILED',state['error'],flush=True);raise

if __name__=='__main__':
 if len(sys.argv) not in (2,3):raise SystemExit('Specify an empty output directory and optional config')
 main(sys.argv[1],sys.argv[2] if len(sys.argv)==3 else CONFIG)
