"""Sequential A_N SegFormer fixed-200 formal runs; no target test access."""
import json,shutil,statistics,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.data_audit.e2_common import sha
from scripts.training.run_an237_segformer_development import idle,command,write
FORMAL=ROOT/'configs/protocols/current/e2_n237_segformer_formal_v1.json'
PROFILE=ROOT/'configs/protocols/current/segformer_mit_b2_imagenet_v1.json'
REGISTRY=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
SPLIT=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
WEIGHT=ROOT/'weights/mit_b2/model.safetensors';PYTHON=ROOT/'.venv/torch-gpu/bin/python'

def main(output):
 output=Path(output).resolve()
 if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must exist and be empty')
 state={'status':'preflight','scope':'A_N SegFormer fixed-200 three seeds; validation is development domain, not independent test','created_utc':datetime.now(timezone.utc).isoformat(),'runs':{}};write(output/'status.json',state)
 try:
  cfg=json.loads(FORMAL.read_text());profile=json.loads(PROFILE.read_text());reg=json.loads(REGISTRY.read_text())
  if (cfg['architecture'],cfg['max_updates'],cfg['training_seeds'],cfg['micro_batch_size'],cfg['gradient_accumulation_steps'],cfg['amp_enabled'],cfg['learning_rate'])!=('segformer',200,[17,42,123],8,1,False,0.0001):raise ValueError('Frozen settings mismatch')
  if cfg['early_stopping'] or cfg['checkpoint_selection']!='last' or cfg['lr_scheduler'] is not None:raise ValueError('Unexpected stopping/checkpoint/scheduler')
  shared=('architecture','pretrained_profile','augmentation','micro_batch_size','gradient_accumulation_steps','optimizer','learning_rate','loss','dice_smooth','bce_weight','dice_weight','amp_enabled','lr_scheduler','early_stopping','checkpoint_selection','data_registry','data_registry_sha256')
  devs=[ROOT/'experiments/uav_AN237_segformer_seed17_dev400_SRPhbmVf/training/run.json',ROOT/'experiments/uav_AN237_segformer_seed42_dev300_Pdojry9U/training/run.json']
  for p,seed,steps in zip(devs,(17,42),(400,300)):
   old=json.loads(p.read_text())
   if (old['status'],old['successful_updates'],old['training_seed'])!=('completed',steps,seed):raise ValueError('Development run incomplete')
   if any(old['config'].get(k)!=cfg.get(k) for k in shared):raise ValueError('Formal and development training settings differ')
   for name,h in old['identity']['source_sha256'].items():
    if sha(ROOT/name)!=h:raise ValueError('Training source differs from development: '+name)
  if sha(REGISTRY)!=cfg['data_registry_sha256'] or reg['status']!='adopted_data_manifests':raise ValueError('Registry hash mismatch')
  manifest=ROOT/reg['units']['A']['path']
  if sha(manifest)!=reg['units']['A']['sha256'] or sha(manifest)!='126ca3cf4e7c2f2cf4d6d60791279409850840ba8b6abcf743cf1af8d432b8d7':raise ValueError('A_N manifest mismatch')
  if sha(SPLIT)!='8788ed446d7c2e9573ce1e9e8b77bff8a26eae4c0763d4eea7698889210c45ba':raise ValueError('Frozen A validation manifest mismatch')
  if sha(WEIGHT)!=profile['weights']['sha256'] or sha(WEIGHT)!='ab18b54f81748427bae1183160822903470bcca0e3121944c0d185b4b1816a95':raise ValueError('ImageNet encoder hash mismatch')
  if shutil.disk_usage(output).free<2_000_000_000:raise RuntimeError('Insufficient disk space')
  source=[FORMAL,PROFILE,REGISTRY,ROOT/'src/training/fixed_updates.py',ROOT/'src/data/e2_training_v1.py',ROOT/'src/data/uav_formal_v1.py',ROOT/'src/data/geometric_augmentation.py',ROOT/'src/data/preprocessing.py',ROOT/'src/data/nodata_v1.py',ROOT/'src/data/uav_data.py',ROOT/'src/models/segformer.py',ROOT/'src/models/deeplabv3plus.py',ROOT/'src/training/segmentation_steps.py',ROOT/'src/training/exploratory.py',ROOT/'src/metrics/checkpoint_evaluation.py',ROOT/'src/metrics/binary_segmentation.py',ROOT/'src/data_audit/e2_common.py',ROOT/'scripts/training/uav_a_v1.py',ROOT/'scripts/training/uav_fixed_updates.py',ROOT/'scripts/training/evaluate_an237_split.py',ROOT/'scripts/training/run_an237_segformer_development.py',Path(__file__)]
  hashes={}
  for p in source:
   rel=p.relative_to(ROOT);target=output/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target);hashes[str(rel)]=sha(p)
  state.update(status='running',preflight={'config_sha256':sha(FORMAL),'weights_sha256':sha(WEIGHT),'manifest_sha256':sha(manifest),
       'validation_manifest_sha256':sha(SPLIT),'source_sha256':hashes,'free_bytes':shutil.disk_usage(output).free,
       'seed17_seed42_used_for_A_development':True,'budget_selection':'200 updates after limited A development; not optimality/stability claim',
       'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()});write(output/'status.json',state)
  results={}
  for seed in (17,42,123):
   for name,h in hashes.items():
    if sha(ROOT/name)!=h:raise ValueError('Source/config changed during run: '+name)
   if sha(manifest)!=reg['units']['A']['sha256'] or sha(WEIGHT)!=profile['weights']['sha256']:raise ValueError('Input changed')
   if shutil.disk_usage(output).free<1_000_000_000:raise RuntimeError('Insufficient disk for checkpoint')
   idle();folder=output/f'seed{seed}';folder.mkdir();state['runs'][str(seed)]={'status':'training'};write(output/'status.json',state);print('TRAIN_START',seed,flush=True)
   command([PYTHON,'-B',ROOT/'scripts/training/uav_fixed_updates.py','--config',FORMAL,'--unit','A','--seed',str(seed),
            '--output-dir',folder/'training','--stop-after-updates','200','--checkpoint-every','100'],folder/'training.log')
   r=json.loads((folder/'training/run.json').read_text());checkpoint=folder/'training/last.pt'
   if (r['status'],r['successful_updates'],r['skipped_updates'],r['training_seed'],r['resume'])!=('completed',200,0,seed,None):raise ValueError('Unexpected training state')
   if r['identity']['validation_every'] is not None or any('A_development_validation' in h for h in r['history']):raise ValueError('Unexpected in-training validation')
   if r['checkpoint_config']['model']!='SMP Segformer' or r['identity']['manifest_sha256']!=sha(manifest) or r['weight_provenance']['sha256']!=sha(WEIGHT) or not r['weight_provenance']['all_encoder_values_match'] or sha(checkpoint)!=r['checkpoint_sha256']:raise ValueError('Model/checkpoint/pretrained provenance mismatch')
   if list((folder/'training').glob('*.pt'))!=[checkpoint]:raise ValueError('Unexpected checkpoint copies')
   state['runs'][str(seed)].update(status='evaluating',successful_updates=200,checkpoint=str(checkpoint));write(output/'status.json',state)
   for split in ('train','val'):
    command([PYTHON,'-B',ROOT/'scripts/training/evaluate_an237_split.py','--checkpoint',checkpoint,'--checkpoint-sha256',sha(checkpoint),
             '--split',split,'--expected-updates','200','--output',folder/f'{split}.json'],folder/f'{split}.log')
   t=json.loads((folder/'train.json').read_text());v=json.loads((folder/'val.json').read_text())
   if t['samples']!=237 or v['samples']!=71 or t['augmentation']!='none' or v['augmentation']!='none':raise ValueError('Unexpected evaluation split')
   extract=lambda z:{'loss':z['evaluation']['loss'],**z['evaluation']['confusion']['metrics']}
   results[str(seed)]={'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'train':extract(t),'validation':extract(v)}
   state['runs'][str(seed)]['status']='completed';write(output/'status.json',state);print('COMPLETED',seed,flush=True)
  summary={}
  for split in ('train','validation'):
   summary[split]={}
   for metric in ('iou','f1','precision','recall','loss'):
    values=[results[str(s)][split][metric] for s in (17,42,123)]
    summary[split][metric]={'mean':statistics.mean(values),'seed_sample_sd':statistics.stdev(values),'values':values}
  write(output/'summary.json',{'status':'completed','scope':state['scope'],'frozen_config':str(FORMAL),'config_sha256':sha(FORMAL),
       'pretrained_sha256':sha(WEIGHT),'seeds':[17,42,123],'results':results,'seed_summary':summary,'test_access':False,
       'seed17_seed42_used_for_A_development':True,'limitation':'71-tile validation is development-domain evaluation, not independent generalization; shared budget not claimed optimal or stable'})
  state.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',state);print('ALL_COMPLETED',flush=True)
 except BaseException as e:
  state.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',state);print('FAILED',state['error'],flush=True);raise

if __name__=='__main__':
 if len(sys.argv)!=2:raise SystemExit('Specify an empty output directory')
 main(sys.argv[1])
