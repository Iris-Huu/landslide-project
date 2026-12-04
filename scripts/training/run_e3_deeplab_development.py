"""Precommitted D-seed17 E3 development comparison, no test-set access."""
import argparse, csv, hashlib, json, random, sys, traceback
from pathlib import Path
import numpy as np
import rasterio, torch
from torch.utils.data import DataLoader, default_collate
from src.data.e3_training_v1 import ROOT,E3UnlabeledTargetDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY,sample_geometry
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.e2_training_v1 import E2TrainingDataset
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import SelfTrainingEngine,build_e3_data,initialize_student_from_d
from src.training.exploratory import evaluate
from src.data_audit.e2_common import sha

OUT=ROOT/'experiments/e3_deeplab_single_seed_development_v1'
PROFILE='configs/protocols/current/uav_a_resnet50_imagenet_v1.json'
D=ROOT/'experiments/uav_D237_deeplab_fixed400_mQto7uuf/seed17/training/last.pt'
D_SHA='a0778a5cb33ff528561922bfdc15552a1141ca742e3cf833dd3c965f0d405c6b'
SPLIT=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
SPLIT_SHA='8788ed446d7c2e9573ce1e9e8b77bff8a26eae4c0763d4eea7698889210c45ba'
CAND=ROOT/'configs/protocols/current/e3_m3_ema_self_training_candidate_v1.json'
M2=ROOT/'configs/protocols/current/e3_m2_histogram_match_v1.json'

def write(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');q.replace(p)

def prepare():
 if (OUT/'config.json').exists():raise FileExistsError('Refusing to overwrite experiment config')
 if sha(D)!=D_SHA or sha(SPLIT)!=SPLIT_SHA:raise ValueError('Frozen D checkpoint or split hash mismatch')
 data=json.loads((ROOT/'configs/protocols/current/e3_d237_a484_unlabeled_data_v1.json').read_text())
 for name,key in [('target_manifest','target_manifest_sha256'),('source_registry','source_registry_sha256')]:
  if sha(ROOT/data[name])!=data[key]:raise ValueError(name+' hash mismatch')
 if sha(ROOT/data['source_manifest']['path'])!=data['source_manifest']['sha256']:raise ValueError('D manifest mismatch')
 m2=json.loads(M2.read_text());m2['enabled']=True;write(OUT/'m2_enabled.json',m2)
 candidate=json.loads(CAND.read_text())
 for group,mode,enable in [('A','source_only',False),('B','source_only',True),('C','self_training',False)]:
  cfg=dict(candidate,mode=mode,freeze_student_batchnorm=True)
  write(OUT/group/'config.json',{'group':group,'engine':cfg,'m2_enabled':enable,'m2_config_sha256':sha(OUT/'m2_enabled.json' if enable else M2),'initial_checkpoint':str(D),'initial_sha256':D_SHA,'updates':200,'batch_source':8,'batch_target':8 if group=='C' else 0,'seed':17,'optimizer':'Adam','learning_rate':.0001,'precision':'FP32','source_sampling_seed':17,'source_augmentation_seed':17,'target_sampling_seed':1701,'target_augmentation_seed':1702,'m2_reference_seed':17,'bn_policy':'student BN eval after every train(); running statistics and counters frozen, affine parameters trainable; teacher eval','source_evaluation':'original D images, no augmentation or M2','validation':'frozen 71 A validation tiles only after training','train_target_labels':'forbidden','test_access':'forbidden','source_iterator':'independent shuffled permutations, complete batches may cross epoch boundary','candidate_not_formal':True})
 write(OUT/'config.json',{'status':'precommitted_development_not_formal','groups':{g:sha(OUT/g/'config.json') for g in 'ABC'},'source_manifest':data['source_manifest'],'target_manifest_sha256':data['target_manifest_sha256'],'validation_split_sha256':SPLIT_SHA,'source_code_sha256':{str(x.relative_to(ROOT)):sha(x) for x in [Path(__file__).resolve(),ROOT/'src/training/e3_ema_self_training.py',ROOT/'src/data/e3_training_v1.py',ROOT/'src/data/e3_m2_histogram.py']},'initial_sha256':D_SHA})
 print('precommitted',flush=True)

def bn_snapshot(m):return {n:v.detach().clone() for n,v in m.named_buffers() if n.endswith(('running_mean','running_var','num_batches_tracked'))}
def bn_ok(m,s):return all(torch.equal(v,s[n]) for n,v in m.named_buffers() if n in s)

def run():
 root=json.loads((OUT/'config.json').read_text())
 for k,v in root['source_code_sha256'].items():
  if sha(ROOT/k)!=v:raise ValueError('Source changed: '+k)
 for g,h in root['groups'].items():
  if sha(OUT/g/'config.json')!=h:raise ValueError('Group config changed')
 if sha(D)!=D_SHA or sha(SPLIT)!=SPLIT_SHA:raise ValueError('Input hash mismatch')
 torch.set_num_threads(4)
 target=E3UnlabeledTargetDataset(PROFILE,None,17)
 rawbase=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m';trainpaths={str(p) for p,_ in target._allowed.values()}
 source_probe,_=build_e3_data(PROFILE,BASIC_GEOMETRY,17,mode='source_only')
 sourcepaths={str((ROOT/r[k]).resolve()) for r in source_probe.base.data.rows for k in ('img_path','mask_path')}
 valnames=[r['filename'] for r in csv.DictReader(SPLIT.open()) if r['split_v1']=='val']
 if len(valnames)!=71:raise ValueError('Wrong validation size')
 valpaths={str((rawbase/k/n).resolve()) for n in valnames for k in ('img','mask')}
 phase={'evaluation':False};counts={'target_train':0,'source':0,'validation':0,'denied':0,'probe':False}
 original=rasterio.open
 def guarded(path,*args,**kwargs):
  x=str(Path(path).resolve());allowed=trainpaths|sourcepaths|(valpaths if phase['evaluation'] else set())
  if x not in allowed:counts['denied']+=1;raise PermissionError('Blocked raster path '+x)
  counts['target_train' if x in trainpaths else 'source' if x in sourcepaths else 'validation']+=1
  return original(path,*args,**kwargs)
 rasterio.open=guarded
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  path=Path(args[0]).resolve();s=str(path)
  if rawbase.resolve() in path.parents and s not in trainpaths and not(phase['evaluation'] and s in valpaths):
   counts['denied']+=1;raise PermissionError('Blocked A-domain path '+s)
 sys.addaudithook(audit)
 try:rasterio.open(rawbase/'mask'/target.rows[0]['filename'])
 except PermissionError:counts['probe']=True
 else:raise RuntimeError('Target mask guard failed')
 preprocessing=json.loads((ROOT/PROFILE).read_text())['preprocessing']
 def evaluate_model(model,name):
  phase['evaluation']=True
  val=FormalUAVDataset(SPLIT,rawbase,'val',preprocessing)
  source=E2TrainingDataset(ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json','D',preprocessing,None,17)
  def call(ds):return evaluate(model,DataLoader(ds,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce')
  a=call(val);b=call(source);phase['evaluation']=False
  result={'validation':a,'source_original':b,'validation_samples':len(val),'source_samples':len(source),'valid_policy':'existing label-assisted validity on labeled evaluation','loss_aggregation':'valid-pixel-weighted mean of batch BCE + batch-pooled Dice','no_augmentation_or_M2':True}
  write(OUT/name/'evaluation.json',result);print('EVALUATED',name,flush=True)
  return result
 for group in 'ABC':
  cfg=json.loads((OUT/group/'config.json').read_text());m2path=OUT/'m2_enabled.json' if cfg['m2_enabled'] else M2
  if sha(m2path)!=cfg['m2_config_sha256']:raise ValueError('M2 config mismatch')
  if (OUT/group/'evaluation.json').exists():print('REUSE',group,flush=True);continue
  torch.manual_seed(17);torch.cuda.manual_seed_all(17);random.seed(17);np.random.seed(17)
  source,unlabeled=build_e3_data(PROFILE,BASIC_GEOMETRY,17,m2_config_path=m2path,m2_enabled=cfg['m2_enabled'],mode=cfg['engine']['mode'])
  if unlabeled is not None:unlabeled.seed=1702
  model,_=build_deeplabv3plus('resnet50');initialize_student_from_d(model,D,D_SHA,'DeepLabV3Plus');model.cuda()
  optimizer=torch.optim.Adam(model.parameters(),lr=.0001);engine=SelfTrainingEngine(model,optimizer,cfg['engine'])
  if not all(p.requires_grad for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for p in (m.weight,m.bias) if p is not None):raise RuntimeError('BN affine not trainable')
  initial_bn=bn_snapshot(model)
  srng=np.random.default_rng(17);trng=np.random.default_rng(1701)
  cursor={'source_epoch':1,'target_epoch':1,'source_pos':0,'target_pos':0,'source_order':srng.permutation(len(source)).tolist(),'target_order':trng.permutation(484).tolist(),'source_trace':[],'history':[],'window':[]}
  cp=OUT/group/'last.pt'
  if cp.exists():
   cursor=engine.restore(cp);srng.bit_generator.state=cursor['source_rng'];trng.bit_generator.state=cursor['target_rng'];print('RESUMED',group,engine.successful_updates,flush=True)
  def next_batch(ds,prefix,rng):
   pieces=[];indices=[]
   for _ in range(8):
    if cursor[prefix+'_pos']==len(cursor[prefix+'_order']):
     cursor[prefix+'_epoch']+=1;cursor[prefix+'_pos']=0;cursor[prefix+'_order']=rng.permutation(len(ds)).tolist()
    epoch=cursor[prefix+'_epoch'];idx=cursor[prefix+'_order'][cursor[prefix+'_pos']];cursor[prefix+'_pos']+=1;ds.set_epoch(epoch);pieces.append(ds[idx]);indices.append((epoch,idx))
   return default_collate(pieces),indices
  print('START',group,'updates',engine.successful_updates,flush=True)
  while engine.successful_updates<200:
   sb,si=next_batch(source,'source',srng);tb=None
   if unlabeled is not None:tb,_=next_batch(unlabeled,'target',trng)
   cursor['source_trace'].extend([[e,i,*map(int,sample_geometry(17,e,i))] for e,i in si])
   def gpu(b):return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items() if k!='matching'}
   record=engine.step(gpu(sb),gpu(tb) if tb is not None else None)
   if not bn_ok(model,initial_bn):raise RuntimeError('Student BN statistics changed')
   if not all(not m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)):raise RuntimeError('Student BN mode wrong')
   cursor['window'].append(record)
   step=engine.successful_updates
   if step%50==0:
    w=cursor['window'];p=[x['pseudo_label_diagnostics'] for x in w if x['pseudo_label_diagnostics'] is not None]
    rec={'updates':step,'source_loss_mean':sum(x['source_loss'] for x in w)/len(w),'target_loss_mean':sum(x['target_loss'] for x in w)/len(w),'pseudo_positive':sum(x['retained_positive'] for x in p),'pseudo_negative':sum(x['retained_negative'] for x in p),'target_valid':sum(x['valid_pixels'] for x in p),'student_bn_unchanged':True}
    cursor['history'].append(rec);cursor['window']=[];cursor['source_rng']=srng.bit_generator.state;cursor['target_rng']=trng.bit_generator.state
    engine.save(cp,extra=cursor);write(OUT/group/'history.json',cursor['history']);write(OUT/group/'status.json',{'status':'running' if step<200 else 'trained','successful_updates':step,'checkpoint_sha256':sha(cp),'access':counts});print('UPDATE',group,json.dumps(rec),flush=True)
  tracehash=hashlib.sha256(json.dumps(cursor['source_trace'],separators=(',',':')).encode()).hexdigest()
  write(OUT/group/'training_summary.json',{'successful_updates':200,'source_trace_sha256':tracehash,'source_trace_entries':len(cursor['source_trace']),'bn_stats_unchanged':bn_ok(model,initial_bn),'bn_affine_trainable':True,'checkpoint_sha256':sha(cp),'history':cursor['history'],'access':counts})
  evaluate_model(model,group);write(OUT/group/'status.json',{'status':'completed','successful_updates':200,'checkpoint_sha256':sha(cp),'source_trace_sha256':tracehash})
  del engine,optimizer,model,source,unlabeled;torch.cuda.empty_cache()
 hashes=[json.loads((OUT/g/'training_summary.json').read_text())['source_trace_sha256'] for g in 'ABC']
 if len(set(hashes))!=1:raise RuntimeError('Source order or geometry differs across groups')
 model,_=build_deeplabv3plus('resnet50');initialize_student_from_d(model,D,D_SHA,'DeepLabV3Plus');model.cuda();evaluate_model(model,'original_D')
 write(OUT/'summary.json',{'status':'completed','source_trace_sha256':hashes[0],'groups':{g:json.loads((OUT/g/'evaluation.json').read_text()) for g in ('original_D','A','B','C')},'access':counts})
 print('ALL_COMPLETED',flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run']);a=parser.parse_args()
 try:prepare() if a.action=='prepare' else run()
 except Exception as e:
  write(OUT/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
