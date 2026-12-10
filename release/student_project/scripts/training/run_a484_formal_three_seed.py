"""A484 fixed-400 three-seed sample-count reference; no target test access."""
import argparse,json,os,shutil,statistics,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.preprocessing import resolve_preprocessing
from src.data_audit.e2_common import sha
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.exploratory import evaluate

FORMAL=ROOT/'configs/protocols/current/e2_n237_deeplab_formal_v1.json'
TEST_TEMPLATE=ROOT/'configs/protocols/current/e2_n237_deeplab_target_test_v1.json'
SPLIT=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
WEIGHT=ROOT/'weights/resnet50/resnet50-0676ba61.pth'
AN=ROOT/'experiments/uav_AN237_deeplab_fixed400_a0dildy8'
PYTHON=ROOT/'.venv/torch-gpu/bin/python'

def write(path,obj):
 tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def preflight():
 if sha(FORMAL)!='0655369039533cdc14da04b2ce1cd51fcb32c9dfb31d835d8f582dfe44b47fb4':raise ValueError('Frozen formal config mismatch')
 if sha(TEST_TEMPLATE)!='61da248793e01ba8eab55a34198824bc5a627a80ee98950572b5e8b5e16f8a85':raise ValueError('Existing frozen test protocol mismatch')
 if sha(SPLIT)!='8788ed446d7c2e9573ce1e9e8b77bff8a26eae4c0763d4eea7698889210c45ba':raise ValueError('Frozen A split mismatch')
 if sha(WEIGHT)!='0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a':raise ValueError('Weight hash mismatch')
 cfg=json.loads(FORMAL.read_text());prior=json.loads((AN/'status.json').read_text())
 if prior['status']!='completed' or not prior['preflight']['shared_settings_match']:raise ValueError('A_N settings not verified')
 for name,digest in prior['preflight']['source_sha256'].items():
  # The target evaluation code changed after A_N, but the training code and data interfaces must match.
  if name.startswith(('src/training/fixed_updates.py','src/data/uav_formal_v1.py','src/data/geometric_augmentation.py','src/data/preprocessing.py','src/data/nodata_v1.py','src/data/uav_data.py','src/models/deeplabv3plus.py','src/training/segmentation_steps.py','scripts/training/uav_a_v1.py','src/data/e2_training_v1.py')) and sha(ROOT/name)!=digest:raise ValueError('A_N training implementation mismatch: '+name)
 return cfg

def prepare(output):
 output=Path(output).resolve()
 if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must exist and be empty')
 formal=preflight();cfg=dict(formal)
 cfg.update(status='a484_spatial_sample_size_reference',data_mode='a484_formal',sampling_seed=None,
            scope='frozen 484 train/71 validation; fixed 400 successful updates; same settings as A_N',test_access=False)
 cfg.pop('data_registry',None);cfg.pop('data_registry_sha256',None)
 cfg.update(training_manifest=str(SPLIT.relative_to(ROOT)),training_manifest_sha256=sha(SPLIT),formal_shared_settings_sha256=sha(FORMAL))
 write(output/'training_config.json',cfg)
 old=json.loads(TEST_TEMPLATE.read_text());p=dict(old)
 p.update(status='preregistered_before_training_pending_checkpoint_hashes',approved_for_evaluation=False,
          scope='A484 spatial fixed-400 three-seed reference; preregistered before training',
          base_frozen_protocol=str(TEST_TEMPLATE),base_frozen_protocol_sha256=sha(TEST_TEMPLATE),
          manifest=str((TEST_TEMPLATE.parent/old['manifest']).resolve()),target_data_dir=str((TEST_TEMPLATE.parent/old['target_data_dir']).resolve()),
          source_sha256={str((TEST_TEMPLATE.parent/k).resolve()):v for k,v in old['source_sha256'].items()},
          runs=[{'id':f'A484_{s}','configuration':'A484','seed':s,'model':{'architecture':'deeplabv3plus','encoder':'resnet50'},
                 'checkpoint':str(output/f'seed{s}/training/last.pt'),'checkpoint_sha256':None} for s in (17,42,123)],
          binding_rule='After training bind each SHA256 to the corresponding final last.pt and verify 400 updates; preserve all other fields; no test evaluation authorized in this run.')
 p.pop('effect_contrasts',None);p.pop('effect_definition',None)
 p['limitations']=['Target test contents are not read during preparation or training.','A484 is a fixed-update sample-count reference, not an N237 factorial cell.','Spatial intervals are conditional on fixed models and this target region.']
 write(output/'target_test_preregistered.json',p)
 write(output/'prepared.json',{'status':'prepared_before_training','prepared_utc':datetime.now(timezone.utc).isoformat(),
       'training_config_sha256':sha(output/'training_config.json'),'target_test_preregistration_sha256':sha(output/'target_test_preregistered.json'),
       'runner_sha256':sha(Path(__file__)),'formal_shared_config_sha256':sha(FORMAL),'manifest_sha256':sha(SPLIT),'weight_sha256':sha(WEIGHT),
       'test_content_read':False,'target_test_inference_run':False})
 print('PREPARED',output,'test_protocol_sha256',sha(output/'target_test_preregistered.json'),flush=True)

def idle():
 good=0;last=0
 while good<3:
  rows=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
  if len(rows)!=1:raise RuntimeError('Expected exactly one GPU')
  mem,util=map(int,rows[0].split(','));ps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip()
  good=good+1 if mem<512 and util<10 and not ps else 0
  if time.monotonic()-last>60:print('GPU_WAIT',json.dumps({'memory_mib':mem,'utilization_percent':util,'processes':ps}),flush=True);last=time.monotonic()
  if good<3:time.sleep(5)

def command(args,log):
 with log.open('x') as f:
  print('command:',json.dumps([str(x) for x in args]),file=f,flush=True)
  subprocess.run([str(x) for x in args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,
     env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'})

def eval_split(checkpoint,expected,split,output):
 if output.exists():raise FileExistsError(output)
 if sha(checkpoint)!=expected:raise ValueError('Checkpoint hash mismatch')
 cp=torch.load(checkpoint,map_location='cpu',weights_only=False);c=cp['config']
 if cp['successful_updates']!=400 or c['train_count']!=484 or c['manifest_sha256']!=sha(SPLIT):raise ValueError('Unexpected A484 checkpoint')
 pre=resolve_preprocessing(c,require_explicit=True)
 data=FormalUAVDataset(SPLIT,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m',split,pre,None,None)
 if len(data)!={'train':484,'val':71}[split]:raise ValueError('Unexpected split count')
 torch.set_num_threads(2);model,_=build_deeplabv3plus('resnet50',None);model.load_state_dict(cp['model'],strict=True);model.cuda()
 r=evaluate(model,DataLoader(data,batch_size=8,shuffle=False,num_workers=0),'cuda:0',threshold=c['threshold'],loss_kind='dice_bce',dice_smooth=c['dice_smooth'],bce_weight=c['bce_weight'],dice_weight=c['dice_weight'])
 write(output,{'status':'completed','scope':f'A484 {split} full split, no augmentation','samples':len(data),'manifest_sha256':sha(SPLIT),
       'checkpoint':str(checkpoint),'checkpoint_sha256':expected,'preprocessing':pre,'valid_policy':c['valid_policy'],'augmentation':'none','evaluation':r})
 print('EVALUATED',split,json.dumps({'loss':r['loss'],**r['confusion']['metrics']}),flush=True)

def queue(output):
 output=Path(output).resolve();prepared=json.loads((output/'prepared.json').read_text());status={'status':'preflight','scope':'A484 fixed-400 sample-count reference; validation is development domain','runs':{},'created_utc':datetime.now(timezone.utc).isoformat()};write(output/'status.json',status)
 try:
  preflight()
  for name,k in [('training_config.json','training_config_sha256'),('target_test_preregistered.json','target_test_preregistration_sha256')]:
   if sha(output/name)!=prepared[k]:raise ValueError('Pre-registered file changed: '+name)
  if sha(Path(__file__))!=prepared['runner_sha256']:raise ValueError('Runner changed after preregistration')
  if shutil.disk_usage(output).free<2_000_000_000:raise RuntimeError('Insufficient disk space')
  prior=json.loads((AN/'summary.json').read_text())
  if prior['status']!='completed' or set(prior['results'])!={'17','42','123'}:raise ValueError('A_N summary incomplete')
  sources=['src/training/fixed_updates.py','src/data/uav_formal_v1.py','src/data/geometric_augmentation.py','src/data/preprocessing.py','src/data/nodata_v1.py','src/data/uav_data.py','src/models/deeplabv3plus.py','src/training/segmentation_steps.py','src/training/exploratory.py','scripts/training/uav_a_v1.py','scripts/training/uav_fixed_updates.py']
  hashes={name:sha(ROOT/name) for name in sources};hashes[str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
  status.update(status='running',preflight={'manifest_sha256':sha(SPLIT),'weights_sha256':sha(WEIGHT),'training_config_sha256':sha(output/'training_config.json'),
        'preregistered_test_config_sha256':prepared['target_test_preregistration_sha256'],'source_sha256':hashes,'free_bytes':shutil.disk_usage(output).free});write(output/'status.json',status)
  results={}
  for seed in (17,42,123):
   for name,h in hashes.items():
    if sha(ROOT/name)!=h:raise ValueError('Source changed during run: '+name)
   if sha(output/'training_config.json')!=prepared['training_config_sha256'] or sha(output/'target_test_preregistered.json')!=prepared['target_test_preregistration_sha256']:raise ValueError('Configuration changed')
   idle();folder=output/f'seed{seed}';folder.mkdir();status['runs'][str(seed)]={'status':'training'};write(output/'status.json',status);print('START',seed,flush=True)
   command([PYTHON,'-B',ROOT/'scripts/training/uav_fixed_updates.py','--config',output/'training_config.json','--seed',str(seed),'--output-dir',folder/'training','--stop-after-updates','400','--checkpoint-every','100'],folder/'training.log')
   r=json.loads((folder/'training/run.json').read_text());cp=folder/'training/last.pt';c=r['checkpoint_config']
   if (r['status'],r['successful_updates'],r['skipped_updates'],r['resume'],c['seed'],c['train_count'])!=('completed',400,0,None,seed,484):raise ValueError('Unexpected training state')
   if r['identity']['manifest_sha256']!=sha(SPLIT) or r['weight_provenance']['sha256']!=sha(WEIGHT) or not r['weight_provenance']['all_encoder_values_match'] or sha(cp)!=r['checkpoint_sha256']:raise ValueError('Provenance mismatch')
   if list((folder/'training').glob('*.pt'))!=[cp]:raise ValueError('Unexpected checkpoint copies')
   status['runs'][str(seed)]={'status':'evaluating','successful_updates':400,'checkpoint':str(cp)};write(output/'status.json',status)
   for split in ('train','val'):
    command([PYTHON,'-B',Path(__file__),'evaluate','--checkpoint',cp,'--checkpoint-sha256',sha(cp),'--split',split,'--output',folder/f'{split}.json'],folder/f'{split}.log')
   def extract(path):
    r=json.loads(path.read_text());return {'loss':r['evaluation']['loss'],**r['evaluation']['confusion']['metrics']}
   results[str(seed)]={'checkpoint':str(cp),'checkpoint_sha256':sha(cp),'train':extract(folder/'train.json'),'validation':extract(folder/'val.json')}
   status['runs'][str(seed)]['status']='completed';write(output/'status.json',status);print('COMPLETED',seed,flush=True)
  summary={}
  for split in ('train','validation'):
   summary[split]={}
   for metric in ('iou','f1','precision','recall','loss'):
    vals=[results[str(s)][split][metric] for s in (17,42,123)]
    summary[split][metric]={'mean':statistics.mean(vals),'seed_sample_sd':statistics.stdev(vals),'values':vals}
  bound=json.loads((output/'target_test_preregistered.json').read_text())
  for run in bound['runs']:run['checkpoint_sha256']=results[str(run['seed'])]['checkpoint_sha256']
  bound['status']='bound_after_training_no_test_inference';bound['approved_for_evaluation']=True
  bound['preregistration_sha256']=prepared['target_test_preregistration_sha256']
  write(output/'target_test_protocol_bound.json',bound)
  write(output/'summary.json',{'status':'completed','scope':status['scope'],'results':results,'seed_summary':summary,
       'A_N_existing_results':prior['results'],'A_N_seed_summary':prior['seed_summary'],
       'fixed_update_exposure_note':'same 400 updates and batch size, but 484 versus 237 tiles entails different repetition and sample composition',
       'A_N_seed42_development_participant':True,'target_test_inference_run':False})
  status.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),bound_test_protocol_sha256=sha(output/'target_test_protocol_bound.json'));write(output/'status.json',status);print('ALL_COMPLETED',flush=True)
 except BaseException as e:
  status.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',status);print('FAILED',status['error'],flush=True);raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','queue','evaluate'));p.add_argument('--output-dir',type=Path);p.add_argument('--checkpoint',type=Path);p.add_argument('--checkpoint-sha256');p.add_argument('--split',choices=('train','val'));p.add_argument('--output',type=Path);a=p.parse_args()
 if a.stage=='prepare':prepare(a.output_dir)
 elif a.stage=='queue':queue(a.output_dir)
 else:eval_split(a.checkpoint,a.checkpoint_sha256,a.split,a.output)
