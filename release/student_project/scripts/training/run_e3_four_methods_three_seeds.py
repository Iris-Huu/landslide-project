"""Frozen four-method E3 development comparison, target test strictly forbidden."""
import argparse,csv,hashlib,json,random,sys,traceback
from pathlib import Path
import numpy as np
import rasterio,torch
from torch.utils.data import DataLoader,default_collate
from src.data.e3_training_v1 import ROOT,E3UnlabeledTargetDataset
from src.data.e2_training_v1 import E2TrainingDataset
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY,sample_geometry
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import SelfTrainingEngine,build_e3_data,initialize_student_from_d
from src.training.e3_classmix import ClassMixEngine
from src.training.exploratory import evaluate
from src.data_audit.e2_common import sha
from scripts.training.run_e3_deeplab_development import PROFILE,SPLIT,SPLIT_SHA,M2,bn_snapshot,bn_ok,write
OUT=ROOT/'experiments/e3_deeplab_four_methods_three_seeds_v1'
CONFIG=ROOT/'configs/protocols/current/e3_deeplab_four_methods_development_v1.json'
OLD=ROOT/'experiments/e3_deeplab_single_seed_development_v1'
CLASS=ROOT/'experiments/e3_deeplab_classmix_development_v1'
DROOT=ROOT/'experiments/uav_D237_deeplab_fixed400_mQto7uuf'
DSHA={17:'a0778a5cb33ff528561922bfdc15552a1141ca742e3cf833dd3c965f0d405c6b',42:'d7392f42441ea824ced8553abe6839b116476be3890b96f7470195684ec5a3d0',123:'d49b2612c4f2df33192d1a012e3c649f127d4cc0795f58f4d470fce212549f50'}

def prepare():
 if CONFIG.exists():raise FileExistsError('Refusing to overwrite configuration')
 if sha(SPLIT)!=SPLIT_SHA:raise ValueError('Frozen split mismatch')
 old=json.loads((OLD/'config.json').read_text());prev={}
 for k,h in old['source_code_sha256'].items():
  if sha(ROOT/k)!=h:raise ValueError('Prior code differs '+k)
 cc=json.loads((CLASS/'config.json').read_text())
 for k,h in cc['source_code_sha256'].items():
  if sha(ROOT/k)!=h:raise ValueError('ClassMix prior code differs '+k)
 for seed in (17,42,123):
  p=DROOT/f'seed{seed}/training/last.pt'
  if sha(p)!=DSHA[seed]:raise ValueError('Initial D checkpoint hash mismatch')
 for group in 'ABCD':
  p=OLD/group if group!='D' else CLASS
  cfg=json.loads((p/'config.json').read_text());status=json.loads((p/'status.json').read_text());ck=torch.load(p/'last.pt',map_location='cpu',weights_only=False,mmap=True)
  if status['status']!='completed' or ck['successful_updates']!=200 or sha(p/'last.pt')!=status['checkpoint_sha256'] or cfg['initial_sha256']!=DSHA[17]:raise ValueError('Seed17 prior mismatch '+group)
  e=ck['config']; expectedmode='source_only' if group in 'AB' else 'self_training'
  if e['mode']!=expectedmode or not e['freeze_student_batchnorm'] or e['ema_decay']!=.99 or e['confidence_threshold']!=.95 or e['target_weight']!=1 or e['target_weight_warmup_successful_updates']!=0 or cfg['batch_source']!=8 or cfg['batch_target']!=(8 if group in 'CD' else 0) or cfg['m2_enabled']!=(group=='B') or ck['optimizer']['param_groups'][0]['lr']!=.0001:raise ValueError('Seed17 settings mismatch '+group)
  prev[group]={'checkpoint':str((p/'last.pt').relative_to(ROOT)),'sha256':status['checkpoint_sha256'],'evaluation':str((p/'evaluation.json').relative_to(ROOT)),'endpoint':'student; verified prior evaluation code evaluates model, not teacher','source_trace_sha256':status['source_trace_sha256'] if group!='D' else json.loads((p/'summary.json').read_text())['source_trace_sha256']}
 if len({v['source_trace_sha256'] for v in prev.values()})!=1:raise ValueError('Seed17 source mismatch')
 data=json.loads((ROOT/'configs/protocols/current/e3_d237_a484_unlabeled_data_v1.json').read_text())
 for k,h in [('target_manifest','target_manifest_sha256'),('source_registry','source_registry_sha256')]:
  if sha(ROOT/data[k])!=data[h]:raise ValueError('Data hash mismatch '+k)
 if sha(ROOT/data['source_manifest']['path'])!=data['source_manifest']['sha256']:raise ValueError('Source manifest mismatch')
 methods={'A':'source-only','B':'source-only + M2','C':'EMA self-training','D':'DACS-style simplified binary ClassMix'}
 code=[Path(__file__).resolve(),ROOT/'src/training/e3_ema_self_training.py',ROOT/'src/training/e3_classmix.py',ROOT/'src/data/e3_training_v1.py',ROOT/'src/data/e3_m2_histogram.py',ROOT/'scripts/training/run_e3_deeplab_development.py']
 cfg={'status':'frozen_e3_limited_development_not_optimal','methods':methods,'seeds':[17,42,123],'initial_D':{str(s):{'path':str((DROOT/f'seed{s}/training/last.pt').relative_to(ROOT)),'sha256':DSHA[s]} for s in DSHA},'seed17_reuse':prev,'planned_runs':{f'{m}_{s}':{'initial_D_seed':s,'output':str((OUT/m/f'seed{s}/last.pt').relative_to(ROOT)),'checkpoint_sha256':None} for s in (42,123) for m in 'ABCD'},'updates':200,'batch_source':8,'batch_target':8,'FP32':True,'Adam_lr':.0001,'bn':'student BN eval after every train; affine trainable; teacher eval','ema':.99,'confidence':.95,'target_weight':1,'warmup':0,'loss':'valid BCE + batch-pooled Dice; source plus target or ClassMix where applicable','source_seed':'training seed','source_augmentation_seed':'training seed','target_sampling_seed':'100 * training seed + 1','target_augmentation_seed':'100 * training seed + 2','classmix_seed':'100 * training seed + 17','m2_reference_seed':17,'evaluation_endpoint':'final student only','evaluation':'D original images and 71 frozen validation, no augmentation or M2; valid-pixel-weighted mean batch loss; no test','input':data,'validation_split_sha256':SPLIT_SHA,'source_code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in code},'prior_scope':'seed17 participated in development, formal test absent'}
 write(CONFIG,cfg);write(OUT/'registry.json',{'status':'precommitted','config_sha256':sha(CONFIG),'runs':dict(cfg['seed17_reuse'],**cfg['planned_runs'])});print('PREPARED',sha(CONFIG),flush=True)

def run():
 cfg=json.loads(CONFIG.read_text());confighash=sha(CONFIG)
 for k,h in cfg['source_code_sha256'].items():
  if sha(ROOT/k)!=h:raise ValueError('Source mismatch '+k)
 if sha(SPLIT)!=SPLIT_SHA:raise ValueError('Split hash mismatch')
 for s in (17,42,123):
  if sha(ROOT/cfg['initial_D'][str(s)]['path'])!=DSHA[s]:raise ValueError('D checkpoint mismatch')
 torch.set_num_threads(4)
 target=E3UnlabeledTargetDataset(PROFILE,None,17);source,_=build_e3_data(PROFILE,BASIC_GEOMETRY,17,mode='source_only')
 raw=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m';trainpaths={str(p) for p,_ in target._allowed.values()};srcpaths={str((ROOT/r[k]).resolve()) for r in source.base.data.rows for k in ('img_path','mask_path')}
 valnames=[r['filename'] for r in csv.DictReader(SPLIT.open()) if r['split_v1']=='val'];valpaths={str((raw/k/n).resolve()) for n in valnames for k in ('img','mask')}
 if len(valnames)!=71:raise ValueError('validation count mismatch')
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
  phase['eval']=True
  val=FormalUAVDataset(SPLIT,raw,'val',pre);sourceval=E2TrainingDataset(ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json','D',pre,None,17)
  def ev(ds):return evaluate(model,DataLoader(ds,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce')
  result={'validation':ev(val),'source_original':ev(sourceval),'validation_samples':len(val),'source_samples':len(sourceval),'no_augmentation_or_M2':True,'endpoint':'student'}
  phase['eval']=False;return result
 for seed in (42,123):
  for group in 'ABCD':
   path=OUT/group/f'seed{seed}';path.mkdir(parents=True,exist_ok=True)
   if (path/'evaluation.json').exists():print('REUSE',group,seed,flush=True);continue
   torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);np.random.seed(seed)
   m2path=OLD/'m2_enabled.json' if group=='B' else M2
   if group=='B' and sha(m2path)!=json.loads((OLD/'B/config.json').read_text())['m2_config_sha256']:raise ValueError('M2 mismatch')
   source,unlabeled=build_e3_data(PROFILE,BASIC_GEOMETRY,seed,m2_config_path=m2path,m2_enabled=group=='B',mode='self_training' if group in 'CD' else 'source_only')
   if unlabeled is not None:unlabeled.seed=100*seed+2
   model,_=build_deeplabv3plus('resnet50');initialize_student_from_d(model,ROOT/cfg['initial_D'][str(seed)]['path'],DSHA[seed],'DeepLabV3Plus');model.cuda();opt=torch.optim.Adam(model.parameters(),lr=.0001)
   ec=json.loads((OLD/('A' if group=='A' else 'B' if group=='B' else 'C')/'config.json').read_text())['engine']
   mixrng=np.random.default_rng(100*seed+17)
   if group=='D':ec=dict(ec,classmix_enabled=True,method='DACS-style binary ClassMix; simplified');engine=ClassMixEngine(model,opt,ec,mixrng)
   else:engine=SelfTrainingEngine(model,opt,ec)
   initial_bn=bn_snapshot(model)
   if any(not p.requires_grad for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for p in (m.weight,m.bias) if p is not None):raise ValueError('BN affine frozen')
   srng=np.random.default_rng(seed);trng=np.random.default_rng(100*seed+1)
   cursor={'source_epoch':1,'target_epoch':1,'source_pos':0,'target_pos':0,'source_order':srng.permutation(len(source)).tolist(),'target_order':trng.permutation(484).tolist(),'source_trace':[],'history':[],'window':[],'protocol_sha256':confighash,'seed':seed,'method':group}
   cp=path/'last.pt'
   if cp.exists():
    cursor=engine.restore(cp)
    if cursor['protocol_sha256']!=confighash or cursor['seed']!=seed or cursor['method']!=group:raise ValueError('Restore run identity mismatch')
    srng.bit_generator.state=cursor['source_rng'];trng.bit_generator.state=cursor['target_rng'];mixrng.bit_generator.state=cursor['mix_rng'];print('RESUME',group,seed,engine.successful_updates,flush=True)
   def next_batch(ds,prefix,rng):
    pieces=[];indices=[]
    for _ in range(8):
     if cursor[prefix+'_pos']==len(cursor[prefix+'_order']):cursor[prefix+'_epoch']+=1;cursor[prefix+'_pos']=0;cursor[prefix+'_order']=rng.permutation(len(ds)).tolist()
     epoch=cursor[prefix+'_epoch'];idx=cursor[prefix+'_order'][cursor[prefix+'_pos']];cursor[prefix+'_pos']+=1;ds.set_epoch(epoch);pieces.append(ds[idx]);indices.append((epoch,idx))
    return default_collate(pieces),indices
   def gpu(b):return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items() if k!='matching'}
   print('START',group,seed,engine.successful_updates,flush=True)
   while engine.successful_updates<200:
    sb,indices=next_batch(source,'source',srng);tb=None
    if unlabeled is not None:tb,_=next_batch(unlabeled,'target',trng)
    cursor['source_trace'].extend([[e,i,*map(int,sample_geometry(seed,e,i))] for e,i in indices]);r=engine.step(gpu(sb),gpu(tb) if tb is not None else None)
    if not bn_ok(model,initial_bn) or any(m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)):raise RuntimeError('BN invariant failed')
    cursor['window'].append(r);step=engine.successful_updates
    if step%50==0:
     w=cursor['window'];p=[x['pseudo_label_diagnostics'] for x in w if x['pseudo_label_diagnostics'] is not None]
     rec={'updates':step,'source_loss_mean':sum(x['source_loss'] for x in w)/len(w),'target_or_mixed_loss_mean':sum(x['target_loss'] for x in w)/len(w),'teacher_valid':sum(x['valid_pixels'] for x in p),'retained_positive':sum(x['retained_positive'] for x in p),'retained_negative':sum(x['retained_negative'] for x in p),'bn_unchanged':True}
     if group=='D':
      for k in ('source_contribution','target_contribution','target_positive_contribution','target_negative_contribution','ignored_pixels'):rec[k]=sum(x['classmix'][k] for x in p)
     cursor['history'].append(rec);cursor['window']=[];cursor.update(source_rng=srng.bit_generator.state,target_rng=trng.bit_generator.state,mix_rng=mixrng.bit_generator.state)
     engine.save(cp,extra=cursor);write(path/'history.json',cursor['history']);write(path/'status.json',{'status':'training' if step<200 else 'trained','successful_updates':step,'checkpoint_sha256':sha(cp)});print('UPDATE',group,seed,json.dumps(rec),flush=True)
   trace=hashlib.sha256(json.dumps(cursor['source_trace'],separators=(',',':')).encode()).hexdigest()
   write(path/'training_summary.json',{'successful_updates':200,'checkpoint_sha256':sha(cp),'source_trace_sha256':trace,'student_bn_unchanged':bn_ok(model,initial_bn),'history':cursor['history'],'access':counts})
   write(path/'evaluation.json',evaluate_model(model));write(path/'status.json',{'status':'completed','successful_updates':200,'checkpoint_sha256':sha(cp),'source_trace_sha256':trace});print('COMPLETED',group,seed,flush=True)
   del source,unlabeled,model,engine,opt;torch.cuda.empty_cache()
  traces=[json.loads((OUT/g/f'seed{seed}'/'training_summary.json').read_text())['source_trace_sha256'] for g in 'ABCD']
  if len(set(traces))!=1:raise RuntimeError('Four methods source trajectories differ')
  model,_=build_deeplabv3plus('resnet50');initialize_student_from_d(model,ROOT/cfg['initial_D'][str(seed)]['path'],DSHA[seed],'DeepLabV3Plus');model.cuda();write(OUT/f'original_D_seed{seed}.json',evaluate_model(model));del model;torch.cuda.empty_cache()
  print('REFERENCE_COMPLETED',seed,flush=True)
 results={};refs={'17':json.loads((OLD/'original_D/evaluation.json').read_text())}
 for seed in (17,42,123):
  if seed!=17:refs[str(seed)]=json.loads((OUT/f'original_D_seed{seed}.json').read_text())
  for g in 'ABCD':
   p=(OLD/g if g!='D' else CLASS) if seed==17 else OUT/g/f'seed{seed}'
   status=json.loads((p/'status.json').read_text())
   if status['status']!='completed' or sha(p/'last.pt')!=status['checkpoint_sha256']:raise ValueError('Final checkpoint mismatch')
   results[f'{g}_{seed}']={'evaluation':json.loads((p/'evaluation.json').read_text()),'checkpoint':str((p/'last.pt').relative_to(ROOT)),'checkpoint_sha256':status['checkpoint_sha256'],'source_trace_sha256':status.get('source_trace_sha256') or json.loads((p/'summary.json').read_text())['source_trace_sha256']}
 write(OUT/'summary.json',{'status':'completed','protocol_sha256':confighash,'runs':results,'reference_original_D':refs,'access':counts});write(OUT/'registry.json',{'status':'completed','config_sha256':confighash,'runs':{k:{'checkpoint':v['checkpoint'],'sha256':v['checkpoint_sha256']} for k,v in results.items()}});print('ALL_COMPLETED',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);a=p.parse_args()
 try:prepare() if a.action=='prepare' else run()
 except Exception as e:write(OUT/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
