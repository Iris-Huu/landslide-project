"""Sequential B/C/D SegFormer queue, reusing fixed updates and train evaluator."""
import fcntl,json,os,shutil,statistics,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from src.data_audit.e2_common import sha
from scripts.training.run_bn237_formal_three_seed import run,write
CONFIG=ROOT/'configs/protocols/current/e2_n237_segformer_formal_v1.json'
REGISTRY=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
PROFILE=ROOT/'configs/protocols/current/segformer_mit_b2_imagenet_v1.json'
WEIGHT=ROOT/'weights/mit_b2/model.safetensors';PYTHON=ROOT/'.venv/torch-gpu/bin/python'

def wait_idle(state,output):
 """Use one approved CUDA probe, stable device identity, memory and process checks."""
 probe=state.get('cuda_preflight',{})
 expected='GPU-b0909f11-55c0-5d6c-6578-abd38a0dcde3'
 if probe.get('status')!='passed' or probe.get('device_uuid')!=expected or not probe.get('probe_exited') or not probe.get('finite'):
  raise RuntimeError('A successful, completed CUDA preflight for this instance is required')
 good=0;last=0
 while good<3:
  lines=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,pci.bus_id,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
  if len(lines)!=1:raise RuntimeError('Expected exactly one allocated GPU')
  uuid,bus,mem,util=[x.strip() for x in lines[0].split(',')];mem=int(mem);util=int(util)
  if uuid!=expected or bus!=probe['pci_bus_id']:raise RuntimeError('Allocated GPU identity changed')
  procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip()
  others=[]
  for f in Path('/proc').glob('[0-9]*/cmdline'):
   try:
    pid=int(f.parent.name);args=f.read_bytes().decode('utf-8','replace').split('\0')
    if pid==os.getpid() or not args or 'python' not in Path(args[0]).name:continue
    scripts=('uav_fixed_updates.py','evaluate_bn237_training.py','run_segformer_bcd_formal_queue.py','run_bn237_formal_three_seed.py','run_an237_segformer_formal_three_seed.py')
    if any(any(a.endswith('/'+x) or a==x or a.endswith('scripts/training/'+x) for x in scripts) for a in args[1:]):others.append(pid)
   except (OSError,ValueError):continue
  state['gpu_observation']={'uuid':uuid,'pci_bus_id':bus,'memory_mib':mem,'gpu_utilization_percent':util,'compute_processes':procs,'other_project_pids':others,
                            'utilization_policy':'utilization alone is not a blocker after verified CUDA probe; exclusivity is not proven'}
  good=good+1 if mem<512 and not procs and not others else 0
  state['status']='waiting_for_idle_gpu';write(output/'status.json',state)
  if time.monotonic()-last>=60:print('GPU_WAIT',json.dumps(state['gpu_observation']),flush=True);last=time.monotonic()
  if good<3:time.sleep(5)

def main(output):
 output=Path(output).resolve()
 if not output.is_dir():raise ValueError('Output directory must exist')
 lock=(output/'queue.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise RuntimeError('Another queue holds this output directory')
 statuspath=output/'status.json'
 if statuspath.exists():
  state=json.loads(statuspath.read_text())
  if state['status']=='failed':raise RuntimeError('Previous queue failed; inspect before resume')
  if state['status']=='completed':raise RuntimeError('Queue already completed')
 else:state={'status':'preflight','scope':'SegFormer E2 B/C/D train only; no target validation or test access','runs':{},'created_utc':datetime.now(timezone.utc).isoformat()}
 write(statuspath,state)
 try:
  cfg=json.loads(CONFIG.read_text());reg=json.loads(REGISTRY.read_text());profile=json.loads(PROFILE.read_text())
  if sha(CONFIG)!='d9aa539363d549e2987db037cba36e25fe822b6f472d6af930ac7138caeeee42' or sha(REGISTRY)!=cfg['data_registry_sha256']:raise ValueError('Frozen config/registry hash mismatch')
  if (cfg['architecture'],cfg['max_updates'],cfg['training_seeds'],cfg['micro_batch_size'],cfg['gradient_accumulation_steps'],cfg['amp_enabled'],cfg['learning_rate'])!=('segformer',200,[17,42,123],8,1,False,0.0001):raise ValueError('Frozen settings mismatch')
  if cfg['early_stopping'] or cfg['checkpoint_selection']!='last' or cfg['lr_scheduler'] is not None:raise ValueError('Unexpected stopping or scheduler')
  if sha(WEIGHT)!=profile['weights']['sha256'] or sha(WEIGHT)!='ab18b54f81748427bae1183160822903470bcca0e3121944c0d185b4b1816a95':raise ValueError('Weight hash mismatch')
  for unit in 'BCD':
   if sha(ROOT/reg['units'][unit]['path'])!=reg['units'][unit]['sha256']:raise ValueError('Manifest hash mismatch: '+unit)
  if shutil.disk_usage(output).free<3_000_000_000:raise RuntimeError('Insufficient disk space for 9 checkpoints')
  source=[CONFIG,REGISTRY,PROFILE,ROOT/'src/training/fixed_updates.py',ROOT/'src/data/e2_training_v1.py',ROOT/'src/data/uav_formal_v1.py',ROOT/'src/data/geometric_augmentation.py',ROOT/'src/data/preprocessing.py',ROOT/'src/data/nodata_v1.py',ROOT/'src/data/uav_data.py',ROOT/'src/models/segformer.py',ROOT/'src/training/segmentation_steps.py',ROOT/'src/training/exploratory.py',ROOT/'src/metrics/checkpoint_evaluation.py',ROOT/'src/metrics/binary_segmentation.py',ROOT/'src/data_audit/e2_common.py',ROOT/'scripts/training/uav_a_v1.py',ROOT/'scripts/training/uav_fixed_updates.py',ROOT/'scripts/training/evaluate_bn237_training.py',ROOT/'scripts/training/run_bn237_formal_three_seed.py',Path(__file__)]
  hashes={}
  for p in source:
   rel=p.relative_to(ROOT);target=output/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True)
   if target.exists():
    if sha(target)!=sha(p):
     revised=output/'source_snapshot_after_gpu_preflight'/rel;revised.parent.mkdir(parents=True,exist_ok=True)
     prior_matches=sha(target)==state.get('preflight',{}).get('source_sha256',{}).get(str(rel))
     revised_matches=revised.exists() and sha(revised)==sha(p)
     if p.resolve()!=Path(__file__).resolve() or not state.get('cuda_preflight') or not (prior_matches or revised_matches):
      raise ValueError('Source snapshot differs on resume: '+str(rel))
     if revised.exists() and sha(revised)!=sha(p):raise ValueError('Revised scheduler snapshot differs')
     if not revised.exists():shutil.copyfile(p,revised)
   else:shutil.copyfile(p,target)
   hashes[str(rel)]=sha(p)
  state.update(status='waiting_for_idle_gpu',preflight={'config_sha256':sha(CONFIG),'registry_sha256':sha(REGISTRY),'manifest_sha256':{u:reg['units'][u]['sha256'] for u in 'BCD'},'weights_sha256':sha(WEIGHT),'free_bytes':shutil.disk_usage(output).free,'source_sha256':hashes});write(output/'status.json',state)
  results={}
  for unit in 'BCD':
   results[unit]={}
   for seed in (17,42,123):
    for name,h in hashes.items():
     if sha(ROOT/name)!=h:raise ValueError('Source/config changed during queue: '+name)
    if sha(ROOT/reg['units'][unit]['path'])!=reg['units'][unit]['sha256'] or sha(WEIGHT)!=profile['weights']['sha256']:raise ValueError('Input changed')
    folder=output/unit/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True);train_dir=folder/'training';checkpoint=train_dir/'last.pt';runfile=train_dir/'run.json'
    r=json.loads(runfile.read_text()) if runfile.exists() else None
    if r and r['status']=='failed':raise RuntimeError('Previous run failed; inspect before resume: '+str(runfile))
    if not r or r['status']!='completed':
     if train_dir.exists() and not checkpoint.exists():raise RuntimeError('Interrupted run has no recoverable checkpoint: '+str(train_dir))
     resume=checkpoint if train_dir.exists() else None
     if resume:
      saved=torch.load(resume,map_location='cpu',weights_only=False)
      if not 0<saved['successful_updates']<200:raise ValueError('Unexpected resume checkpoint step')
     wait_idle(state,output);state['status']='running';state['runs'][f'{unit}_{seed}']={'status':'training','resume':str(resume) if resume else None};write(output/'status.json',state);print('TRAIN_START',unit,seed,'resume',bool(resume),flush=True)
     args=[PYTHON,'-B',ROOT/'scripts/training/uav_fixed_updates.py','--config',CONFIG,'--unit',unit,'--seed',str(seed),'--output-dir',train_dir,'--stop-after-updates','200','--checkpoint-every','100']
     if resume:args+=['--resume',resume]
     log=folder/'training.log' if not (folder/'training.log').exists() else folder/f'training_resume_{saved["successful_updates"]}.log'
     run(args,log);r=json.loads(runfile.read_text())
    if (r['status'],r['successful_updates'],r['skipped_updates'],r['training_seed'])!=('completed',200,0,seed):raise ValueError('Unexpected training state')
    if r['identity']['validation_every'] is not None or r['target_validation_access']!='disabled' or r['target_test_access']!='disabled':raise ValueError('Unexpected target validation/test access')
    if r['checkpoint_config']['model']!='SMP Segformer' or r['identity']['manifest_sha256']!=reg['units'][unit]['sha256'] or r['weight_provenance']['sha256']!=sha(WEIGHT) or not r['weight_provenance']['all_encoder_values_match'] or sha(checkpoint)!=r['checkpoint_sha256']:raise ValueError('Checkpoint provenance mismatch')
    if list((folder/'training').glob('*.pt'))!=[checkpoint]:raise ValueError('Unexpected checkpoint copies')
    state['runs'].setdefault(f'{unit}_{seed}',{}).update(status='evaluating',successful_updates=200,checkpoint=str(checkpoint));write(output/'status.json',state)
    if not (folder/'train.json').exists():
     wait_idle(state,output)
     run([PYTHON,'-B',ROOT/'scripts/training/evaluate_bn237_training.py','--unit',unit,'--skip-source-breakdown','--checkpoint',checkpoint,'--checkpoint-sha256',sha(checkpoint),'--expected-updates','200','--output',folder/'train.json'],folder/('train.log' if not (folder/'train.log').exists() else 'train_resume.log'))
    e=json.loads((folder/'train.json').read_text())
    if e['samples']!=237 or e['augmentation']!='none' or e['manifest_sha256']!=reg['units'][unit]['sha256'] or e['checkpoint_sha256']!=sha(checkpoint):raise ValueError('Evaluation split mismatch')
    results[unit][str(seed)]={'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'train':{'loss':e['evaluation']['loss'],**e['evaluation']['confusion']['metrics']}}
    state['runs'][f'{unit}_{seed}'].update(status='completed',metrics=results[unit][str(seed)]['train']);write(output/'status.json',state);print('COMPLETED',unit,seed,flush=True)
   aggregate={}
   for metric in ('loss','iou','f1','precision','recall'):
    vals=[results[unit][str(s)]['train'][metric] for s in (17,42,123)]
    aggregate[metric]={'mean':statistics.mean(vals),'seed_sample_sd':statistics.stdev(vals),'values':vals}
   write(output/unit/'summary.json',{'status':'completed','scope':f'{unit}237 train fit diagnostic','results':results[unit],'train_seed_summary':aggregate})
  write(output/'summary.json',{'status':'completed','scope':state['scope'],'results':results,'unit_summaries':{u:str(output/u/'summary.json') for u in 'BCD'},'limitation':'Training metrics only; no target validation/test evaluation.'})
  state.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',state);print('ALL_COMPLETED',flush=True)
 except BaseException as e:
  state.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',state);print('FAILED',state['error'],flush=True);raise

if __name__=='__main__':
 if len(sys.argv)!=2:raise SystemExit('Specify an empty output directory')
 main(sys.argv[1])
