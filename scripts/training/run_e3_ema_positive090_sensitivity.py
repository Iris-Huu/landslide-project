"""Precommitted positive-threshold-only E3 EMA sensitivity run."""
import argparse,csv,hashlib,json,random,statistics,sys,traceback
from pathlib import Path
import numpy as np
import rasterio,torch
from torch.utils.data import DataLoader,default_collate
from src.data.e3_training_v1 import ROOT,E3UnlabeledTargetDataset
from src.data.e2_training_v1 import E2TrainingDataset
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY,sample_geometry
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import build_e3_data,initialize_student_from_d
from src.training.e3_asymmetric_pseudo import AsymmetricEMAEngine
from src.training.exploratory import evaluate
from src.data_audit.e2_common import sha
from scripts.training.run_e3_deeplab_development import PROFILE,SPLIT,SPLIT_SHA,bn_snapshot,bn_ok,write
from scripts.training.run_e3_four_methods_three_seeds import DSHA,DROOT
OUT=ROOT/'experiments/e3_ema_positive090_sensitivity_v1'
CONFIG=ROOT/'configs/protocols/current/e3_ema_positive090_sensitivity_v1.json'
OLD=ROOT/'experiments/e3_deeplab_four_methods_three_seeds_v1'
OLD_CONFIG=ROOT/'configs/protocols/current/e3_deeplab_four_methods_development_v1.json'
SINGLE=ROOT/'experiments/e3_deeplab_single_seed_development_v1'

def prepare():
 if CONFIG.exists():raise FileExistsError('Refusing to overwrite configuration')
 base=json.loads(OLD_CONFIG.read_text());summary=json.loads((OLD/'summary.json').read_text())
 if summary['status']!='completed' or summary['protocol_sha256']!=sha(OLD_CONFIG):raise ValueError('Prior baseline mismatch')
 for name,digest in base['source_code_sha256'].items():
  if sha(ROOT/name)!=digest:raise ValueError('Prior source mismatch '+name)
 for seed in (17,42,123):
  p=ROOT/base['initial_D'][str(seed)]['path'];r=summary['runs'][f'C_{seed}']
  if sha(p)!=DSHA[seed] or sha(ROOT/r['checkpoint'])!=r['checkpoint_sha256']:raise ValueError('Model hash mismatch')
  c=torch.load(ROOT/r['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
  if c['successful_updates']!=200 or c['config']['confidence_threshold']!=.95 or c['config']['mode']!='self_training' or not c['config']['freeze_student_batchnorm']:raise ValueError('Prior baseline config mismatch')
  if c['config']!=torch.load(ROOT/summary['runs']['C_17']['checkpoint'],map_location='cpu',weights_only=False,mmap=True)['config']:raise ValueError('Old seed configs differ')
 code=[Path(__file__).resolve(),ROOT/'src/training/e3_asymmetric_pseudo.py',ROOT/'src/training/e3_ema_self_training.py',ROOT/'src/data/e3_training_v1.py',ROOT/'src/data/e3_m2_histogram.py',ROOT/'scripts/training/run_e3_four_methods_three_seeds.py']
 cfg={'status':'single_global_sensitivity_candidate_not_frozen','reference_protocol':str(OLD_CONFIG.relative_to(ROOT)),'reference_protocol_sha256':sha(OLD_CONFIG),'reference_summary_sha256':sha(OLD/'summary.json'),'only_experiment_variable':'positive teacher probability threshold .95 -> .90','negative_probability_threshold':.05,'positive_probability_threshold':.90,'positive_rule':'p>=0.90','negative_rule':'p<=0.05','other_pixels':'ignored and intersect target validity','initial_D':base['initial_D'],'seeds':[17,42,123],'updates':200,'batch_source':8,'batch_target':8,'optimizer':'Adam','lr':.0001,'precision':'FP32','bn':'frozen running stats; trainable affine','ema':.99,'target_weight':1,'warmup':0,'evaluation_endpoint':'last student','m2':False,'classmix':False,'source_trace':'identical baseline','target_sampling':'same seed, iterator and target augmentation as baseline','loss':'unchanged valid-pixel BCE + batch-pooled Dice','source_code_sha256':{str(x.relative_to(ROOT)):sha(x) for x in code}}
 write(CONFIG,cfg);write(OUT/'registry.json',{'status':'precommitted','config_sha256':sha(CONFIG),'seeds':{str(s):{'initial':cfg['initial_D'][str(s)],'checkpoint':str((OUT/f'seed{s}/last.pt').relative_to(ROOT)),'sha256':None} for s in cfg['seeds']}});print('PREPARED',sha(CONFIG),flush=True)

def run():
 cfg=json.loads(CONFIG.read_text());configsha=sha(CONFIG);base=json.loads(OLD_CONFIG.read_text());old=json.loads((OLD/'summary.json').read_text())
 if sha(OLD_CONFIG)!=cfg['reference_protocol_sha256'] or sha(OLD/'summary.json')!=cfg['reference_summary_sha256'] or sha(SPLIT)!=SPLIT_SHA:raise ValueError('Baseline or split changed')
 for name,h in cfg['source_code_sha256'].items():
  if sha(ROOT/name)!=h:raise ValueError('Source mismatch '+name)
 for seed in cfg['seeds']:
  if sha(ROOT/cfg['initial_D'][str(seed)]['path'])!=DSHA[seed]:raise ValueError('Initial D checkpoint mismatch')
 torch.set_num_threads(4)
 target=E3UnlabeledTargetDataset(PROFILE,None,17);source,_=build_e3_data(PROFILE,BASIC_GEOMETRY,17,mode='source_only')
 raw=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m';trainpaths={str(p) for p,_ in target._allowed.values()};srcpaths={str((ROOT/r[k]).resolve()) for r in source.base.data.rows for k in ('img_path','mask_path')}
 valnames=[r['filename'] for r in csv.DictReader(SPLIT.open()) if r['split_v1']=='val'];valpaths={str((raw/k/n).resolve()) for n in valnames for k in ('img','mask')}
 if len(valnames)!=71:raise ValueError('Validation count mismatch')
 phase={'eval':False};counts={'target_train':0,'source':0,'validation':0,'denied':0,'probe':False};realopen=rasterio.open
 def guarded(path,*args,**kw):
  x=str(Path(path).resolve());allowed=trainpaths|srcpaths|(valpaths if phase['eval'] else set())
  if x not in allowed:counts['denied']+=1;raise PermissionError('Blocked raster '+x)
  counts['target_train' if x in trainpaths else 'source' if x in srcpaths else 'validation']+=1
  return realopen(path,*args,**kw)
 rasterio.open=guarded
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  x=Path(args[0]).resolve();s=str(x)
  if raw.resolve() in x.parents and s not in trainpaths and not(phase['eval'] and s in valpaths):counts['denied']+=1;raise PermissionError('Blocked A-domain path '+s)
 sys.addaudithook(audit)
 try:rasterio.open(raw/'mask'/target.rows[0]['filename'])
 except PermissionError:counts['probe']=True
 else:raise RuntimeError('Target mask protection failed')
 pre=json.loads((ROOT/PROFILE).read_text())['preprocessing']
 def evaluate_model(model):
  phase['eval']=True;val=FormalUAVDataset(SPLIT,raw,'val',pre);sourceval=E2TrainingDataset(ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json','D',pre,None,17)
  def ev(ds):return evaluate(model,DataLoader(ds,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce')
  result={'validation':ev(val),'source_original':ev(sourceval),'validation_samples':len(val),'source_samples':len(sourceval),'no_augmentation_or_M2':True,'endpoint':'student'};phase['eval']=False;return result
 for seed in cfg['seeds']:
  path=OUT/f'seed{seed}';path.mkdir(parents=True,exist_ok=True)
  if (path/'evaluation.json').exists():print('REUSE',seed,flush=True);continue
  torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);np.random.seed(seed)
  source,unlabeled=build_e3_data(PROFILE,BASIC_GEOMETRY,seed,m2_enabled=False,mode='self_training');unlabeled.seed=100*seed+2
  model,_=build_deeplabv3plus('resnet50');initialize_student_from_d(model,ROOT/cfg['initial_D'][str(seed)]['path'],DSHA[seed],'DeepLabV3Plus');model.cuda();opt=torch.optim.Adam(model.parameters(),lr=.0001)
  base_cp=torch.load(ROOT/old['runs'][f'C_{seed}']['checkpoint'],map_location='cpu',weights_only=False,mmap=True);ec=dict(base_cp['config'],positive_probability_threshold=.90,negative_probability_threshold=.05)
  engine=AsymmetricEMAEngine(model,opt,ec);initial_bn=bn_snapshot(model)
  srng=np.random.default_rng(seed);trng=np.random.default_rng(100*seed+1)
  cursor={'source_epoch':1,'target_epoch':1,'source_pos':0,'target_pos':0,'source_order':srng.permutation(len(source)).tolist(),'target_order':trng.permutation(484).tolist(),'source_trace':[],'target_trace':[],'history':[],'window':[],'protocol_sha256':configsha,'seed':seed}
  cp=path/'last.pt'
  if cp.exists():
   cursor=engine.restore(cp)
   if cursor['protocol_sha256']!=configsha or cursor['seed']!=seed:raise ValueError('Resume identity mismatch')
   srng.bit_generator.state=cursor['source_rng'];trng.bit_generator.state=cursor['target_rng'];print('RESUME',seed,engine.successful_updates,flush=True)
  def next_batch(ds,prefix,rng):
   pieces=[];indices=[]
   for _ in range(8):
    if cursor[prefix+'_pos']==len(cursor[prefix+'_order']):cursor[prefix+'_epoch']+=1;cursor[prefix+'_pos']=0;cursor[prefix+'_order']=rng.permutation(len(ds)).tolist()
    epoch=cursor[prefix+'_epoch'];idx=cursor[prefix+'_order'][cursor[prefix+'_pos']];cursor[prefix+'_pos']+=1;ds.set_epoch(epoch);pieces.append(ds[idx]);indices.append((epoch,idx))
   return default_collate(pieces),indices
  def gpu(b):return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items() if k!='matching'}
  print('START',seed,engine.successful_updates,flush=True)
  while engine.successful_updates<200:
   sb,si=next_batch(source,'source',srng);tb,ti=next_batch(unlabeled,'target',trng)
   cursor['source_trace'].extend([[e,i,*map(int,sample_geometry(seed,e,i))] for e,i in si]);cursor['target_trace'].extend([[e,i,*map(int,sample_geometry(100*seed+2,e,i))] for e,i in ti]);r=engine.step(gpu(sb),gpu(tb))
   if not bn_ok(model,initial_bn) or any(m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)):raise RuntimeError('BN invariant failed')
   cursor['window'].append(r);step=engine.successful_updates
   if step%50==0:
    w=cursor['window'];p=[x['pseudo_label_diagnostics'] for x in w];valid=sum(x['valid_pixels'] for x in p);pred=sum(x['teacher_predicted_positive'] for x in p)
    rec={'updates':step,'source_loss_mean':sum(x['source_loss'] for x in w)/len(w),'target_loss_mean':sum(x['target_loss'] for x in w)/len(w),'teacher_valid':valid,'teacher_predicted_positive':pred,'teacher_predicted_positive_fraction':pred/valid,'retained_positive':sum(x['retained_positive'] for x in p),'retained_negative':sum(x['retained_negative'] for x in p),'bn_unchanged':True}
    cursor['history'].append(rec);cursor['window']=[];cursor.update(source_rng=srng.bit_generator.state,target_rng=trng.bit_generator.state);engine.save(cp,extra=cursor);write(path/'history.json',cursor['history']);write(path/'status.json',{'status':'training' if step<200 else 'trained','successful_updates':step,'checkpoint_sha256':sha(cp)});print('UPDATE',seed,json.dumps(rec),flush=True)
  trace=hashlib.sha256(json.dumps(cursor['source_trace'],separators=(',',':')).encode()).hexdigest()
  prior=base_cp['extra'];checks={'source_trace_equal':trace==old['runs'][f'C_{seed}']['source_trace_sha256'],'target_epoch_equal':cursor['target_epoch']==prior['target_epoch'],'target_position_equal':cursor['target_pos']==prior['target_pos'],'target_order_equal':cursor['target_order']==prior['target_order'],'target_rng_equal':cursor['target_rng']==prior['target_rng'],'target_augmentation_seed_equal':unlabeled.seed==100*seed+2}
  if not all(checks.values()):raise RuntimeError('Baseline data trajectory mismatch '+str(checks))
  write(path/'training_summary.json',{'successful_updates':200,'checkpoint_sha256':sha(cp),'source_trace_sha256':trace,'target_trace_sha256':hashlib.sha256(json.dumps(cursor['target_trace'],separators=(',',':')).encode()).hexdigest(),'baseline_trajectory_checks':checks,'history':cursor['history'],'access':counts})
  write(path/'evaluation.json',evaluate_model(model));write(path/'status.json',{'status':'completed','successful_updates':200,'checkpoint_sha256':sha(cp),'baseline_trajectory_checks':checks});print('COMPLETED',seed,flush=True)
  del source,unlabeled,model,engine,opt,base_cp;torch.cuda.empty_cache()
 metrics=('iou','f1','precision','recall');allruns={};agg={}
 for method in ('A','C','positive090'):
  for seed in cfg['seeds']:
   if method=='positive090':
    p=OUT/f'seed{seed}';status=json.loads((p/'status.json').read_text())
    if status['status']!='completed' or sha(p/'last.pt')!=status['checkpoint_sha256']:raise ValueError('Final hash mismatch')
    ev=json.loads((p/'evaluation.json').read_text())
   else:ev=old['runs'][f'{method}_{seed}']['evaluation']
   allruns[f'{method}_{seed}']=ev
 for scope in ('validation','source_original'):
  agg[scope]={}
  for method in ('A','C','positive090'):
   vals=[allruns[f'{method}_{s}'][scope] for s in cfg['seeds']]
   agg[scope][method]={k:{'seeds':{str(s):v['confusion']['metrics'][k] for s,v in zip(cfg['seeds'],vals)},'mean':statistics.mean(v['confusion']['metrics'][k] for v in vals),'sample_sd':statistics.stdev(v['confusion']['metrics'][k] for v in vals)} for k in metrics}
   agg[scope][method]['loss']={'seeds':{str(s):v['loss'] for s,v in zip(cfg['seeds'],vals)},'mean':statistics.mean(v['loss'] for v in vals),'sample_sd':statistics.stdev(v['loss'] for v in vals)}
 write(OUT/'summary.json',{'status':'completed','config_sha256':configsha,'runs':allruns,'statistics':agg,'access':counts});write(OUT/'registry.json',{'status':'completed','config_sha256':configsha,'seeds':{str(s):{'checkpoint':str((OUT/f'seed{s}/last.pt').relative_to(ROOT)),'sha256':sha(OUT/f'seed{s}/last.pt')} for s in cfg['seeds']}});print('ALL_COMPLETED',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);a=p.parse_args()
 try:prepare() if a.action=='prepare' else run()
 except Exception as e:write(OUT/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
