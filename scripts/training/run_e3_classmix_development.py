"""One precommitted DACS-style ClassMix development experiment."""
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
from src.training.e3_ema_self_training import build_e3_data,initialize_student_from_d
from src.training.e3_classmix import ClassMixEngine
from src.training.exploratory import evaluate
from src.data_audit.e2_common import sha
from scripts.training.run_e3_deeplab_development import PROFILE,D,D_SHA,SPLIT,SPLIT_SHA,M2,bn_snapshot,bn_ok,write

OUT=ROOT/'experiments/e3_deeplab_classmix_development_v1'
OLD=ROOT/'experiments/e3_deeplab_single_seed_development_v1'

def prepare():
 p=OUT/'config.json'
 if p.exists():raise FileExistsError('Refuse to replace existing ClassMix configuration')
 old=json.loads((OLD/'config.json').read_text());prev=json.loads((OLD/'C/config.json').read_text())
 for name,h in old['source_code_sha256'].items():
  if sha(ROOT/name)!=h:raise RuntimeError('Prior training source mismatch: '+name)
 if sha(D)!=D_SHA or sha(SPLIT)!=SPLIT_SHA or sha(OLD/'C/config.json')!=old['groups']['C']:raise RuntimeError('Input hash mismatch')
 for n in ('A','B','C'):
  status=json.loads((OLD/n/'status.json').read_text())
  if status['status']!='completed' or status['successful_updates']!=200:raise RuntimeError('Prior development incomplete')
 c=dict(prev);c['group']='classmix';c['engine']=dict(prev['engine'],classmix_enabled=True,method='DACS-style binary ClassMix; simplified')
 c.update({'classmix_seed':1717,'class_choice':'uniformly choose one of present source classes 0/1; if one present choose it; if no valid pixels paste none','loss':'unmixed source BCE+Dice + 1 * mixed valid-pixel BCE+Dice','mixed_pixel_weight':'1 for valid selected source or valid target pseudo-label confidence >=0.95; otherwise 0','paper':'https://openaccess.thecvf.com/content/WACV2021/html/Tranheden_DACS_Domain_Adaptation_via_Cross-Domain_Mixed_Sampling_WACV_2021_paper.html','simplifications':'binary segmentation, per-pixel hard confidence filter and BCE+Dice, no DACS color jitter or gaussian blur; fixed BN and supplied EMA settings','original_development_configuration_sha256':old['groups']['C'],'source_manifest':old['source_manifest'],'target_manifest_sha256':old['target_manifest_sha256'],'validation_split_sha256':SPLIT_SHA,'source_code_sha256':{str(x.relative_to(ROOT)):sha(x) for x in [Path(__file__).resolve(),ROOT/'src/training/e3_classmix.py',ROOT/'src/training/e3_ema_self_training.py',ROOT/'src/data/e3_training_v1.py',ROOT/'src/data/e3_m2_histogram.py',ROOT/'scripts/training/run_e3_deeplab_development.py']}})
 write(p,c);print('PREPARED',sha(p),flush=True)

def run():
 cfg=json.loads((OUT/'config.json').read_text())
 for p,h in cfg['source_code_sha256'].items():
  if sha(ROOT/p)!=h:raise ValueError('Code hash mismatch '+p)
 if sha(D)!=D_SHA or sha(SPLIT)!=SPLIT_SHA or sha(M2)!=cfg['m2_config_sha256']:raise ValueError('Input hash mismatch')
 torch.set_num_threads(4)
 target=E3UnlabeledTargetDataset(PROFILE,None,17)
 src,_=build_e3_data(PROFILE,BASIC_GEOMETRY,17,mode='source_only')
 rawbase=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m';trainpaths={str(p) for p,_ in target._allowed.values()}
 sourcepaths={str((ROOT/r[k]).resolve()) for r in src.base.data.rows for k in ('img_path','mask_path')}
 valnames=[r['filename'] for r in csv.DictReader(SPLIT.open()) if r['split_v1']=='val'];valpaths={str((rawbase/k/n).resolve()) for n in valnames for k in ('img','mask')}
 if len(valnames)!=71:raise ValueError('Unexpected validation count')
 phase={'evaluation':False};counts={'target_train':0,'source':0,'validation':0,'denied':0,'probe':False}
 original=rasterio.open
 def guarded(path,*args,**kw):
  x=str(Path(path).resolve());allowed=trainpaths|sourcepaths|(valpaths if phase['evaluation'] else set())
  if x not in allowed:counts['denied']+=1;raise PermissionError('Blocked raster '+x)
  counts['target_train' if x in trainpaths else 'source' if x in sourcepaths else 'validation']+=1
  return original(path,*args,**kw)
 rasterio.open=guarded
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  path=Path(args[0]).resolve();s=str(path)
  if rawbase.resolve() in path.parents and s not in trainpaths and not(phase['evaluation'] and s in valpaths):counts['denied']+=1;raise PermissionError('Blocked A-domain path '+s)
 sys.addaudithook(audit)
 try:rasterio.open(rawbase/'mask'/target.rows[0]['filename'])
 except PermissionError:counts['probe']=True
 else:raise RuntimeError('Target mask protection failed')
 def initialize():
  torch.manual_seed(17);torch.cuda.manual_seed_all(17);random.seed(17);np.random.seed(17)
  source,unlabeled=build_e3_data(PROFILE,BASIC_GEOMETRY,17,m2_enabled=False,mode='self_training');unlabeled.seed=1702
  model,_=build_deeplabv3plus('resnet50');initialize_student_from_d(model,D,D_SHA,'DeepLabV3Plus');model.cuda()
  optimizer=torch.optim.Adam(model.parameters(),lr=.0001);mixrng=np.random.default_rng(1717);engine=ClassMixEngine(model,optimizer,cfg['engine'],mixrng)
  return source,unlabeled,model,engine,mixrng
 def to_gpu(b):return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items() if k!='matching'}
 def batch(ds,ids):return default_collate([ds[i] for i in ids])
 # A disposable real-data GPU update; actual run starts afresh below.
 if not (OUT/'gpu_smoke.json').exists():
  source,target2,model,engine,mixrng=initialize();source.set_epoch(1);target2.set_epoch(1);before=bn_snapshot(model)
  s=to_gpu(batch(source,list(range(8))));t=to_gpu(batch(target2,list(range(8))))
  result=engine.step(s,t)
  if result['successful_updates']!=1 or not bn_ok(model,before) or any(p.grad is not None for p in engine.teacher.model.parameters()):raise RuntimeError('GPU smoke invariant failed')
  write(OUT/'gpu_smoke.json',{'status':'passed','batch_source':8,'batch_target':8,'student_bn_unchanged':True,'teacher_eval':not engine.teacher.model.training,'teacher_gradient_absent':True,'result':result,'access':counts,'discarded_before_development':True});print('GPU_SMOKE_PASSED',flush=True)
  del source,target2,model,engine,s,t;torch.cuda.empty_cache()
 source,unlabeled,model,engine,mixrng=initialize();initial_bn=bn_snapshot(model)
 if any(not p.requires_grad for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for p in (m.weight,m.bias) if p is not None):raise RuntimeError('BN affine frozen unexpectedly')
 srng=np.random.default_rng(17);trng=np.random.default_rng(1701)
 cursor={'source_epoch':1,'target_epoch':1,'source_pos':0,'target_pos':0,'source_order':srng.permutation(len(source)).tolist(),'target_order':trng.permutation(len(unlabeled)).tolist(),'source_trace':[],'history':[],'window':[]}
 cp=OUT/'last.pt'
 if cp.exists():
  cursor=engine.restore(cp);srng.bit_generator.state=cursor['source_rng'];trng.bit_generator.state=cursor['target_rng'];mixrng.bit_generator.state=cursor['mix_rng'];print('RESUMED',engine.successful_updates,flush=True)
 def next_batch(ds,prefix,rng):
  pieces=[];indices=[]
  for _ in range(8):
   if cursor[prefix+'_pos']==len(cursor[prefix+'_order']):cursor[prefix+'_epoch']+=1;cursor[prefix+'_pos']=0;cursor[prefix+'_order']=rng.permutation(len(ds)).tolist()
   epoch=cursor[prefix+'_epoch'];idx=cursor[prefix+'_order'][cursor[prefix+'_pos']];cursor[prefix+'_pos']+=1;ds.set_epoch(epoch);pieces.append(ds[idx]);indices.append((epoch,idx))
  return default_collate(pieces),indices
 print('TRAIN_START',engine.successful_updates,flush=True)
 while engine.successful_updates<200:
  sb,si=next_batch(source,'source',srng);tb,_=next_batch(unlabeled,'target',trng)
  cursor['source_trace'].extend([[e,i,*map(int,sample_geometry(17,e,i))] for e,i in si])
  r=engine.step(to_gpu(sb),to_gpu(tb));step=engine.successful_updates
  if not bn_ok(model,initial_bn) or any(m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)):raise RuntimeError('BN invariant failed')
  cursor['window'].append(r)
  if step%50==0:
   w=cursor['window'];p=[x['pseudo_label_diagnostics'] for x in w];m=[x['classmix'] for x in p]
   rec={'updates':step,'source_loss_mean':sum(x['source_loss'] for x in w)/len(w),'mixed_loss_mean':sum(x['target_loss'] for x in w)/len(w),'teacher_valid_pixels':sum(x['valid_pixels'] for x in p),'teacher_retained_positive':sum(x['retained_positive'] for x in p),'teacher_retained_negative':sum(x['retained_negative'] for x in p),**{k:sum(x[k] for x in m) for k in ('source_contribution','target_contribution','target_positive_contribution','target_negative_contribution','ignored_pixels')},'bn_unchanged':True}
   cursor['history'].append(rec);cursor['window']=[];cursor['source_rng']=srng.bit_generator.state;cursor['target_rng']=trng.bit_generator.state;cursor['mix_rng']=mixrng.bit_generator.state
   engine.save(cp,extra=cursor);write(OUT/'history.json',cursor['history']);write(OUT/'status.json',{'status':'training' if step<200 else 'trained','successful_updates':step,'checkpoint_sha256':sha(cp)});print('UPDATE',json.dumps(rec),flush=True)
 trace=hashlib.sha256(json.dumps(cursor['source_trace'],separators=(',',':')).encode()).hexdigest()
 oldsummary=json.loads((OLD/'summary.json').read_text())
 if trace!=oldsummary['source_trace_sha256']:raise RuntimeError('Source sampling or augmentation differs from previous')
 phase['evaluation']=True;pre=json.loads((ROOT/PROFILE).read_text())['preprocessing']
 val=FormalUAVDataset(SPLIT,rawbase,'val',pre);ds=E2TrainingDataset(ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json','D',pre,None,17)
 def ev(ds):return evaluate(model,DataLoader(ds,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce')
 evaluation={'validation':ev(val),'source_original':ev(ds),'validation_samples':len(val),'source_samples':len(ds),'no_augmentation_or_M2':True}
 write(OUT/'evaluation.json',evaluation);write(OUT/'summary.json',{'status':'completed','successful_updates':engine.successful_updates,'checkpoint_sha256':sha(cp),'source_trace_sha256':trace,'same_source_trace_as_prior':True,'history':cursor['history'],'evaluation':evaluation,'access':counts,'peak_gpu_bytes':torch.cuda.max_memory_allocated()});write(OUT/'status.json',{'status':'completed','successful_updates':200,'checkpoint_sha256':sha(cp)});print('ALL_COMPLETED',flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','run']);a=parser.parse_args()
 try:prepare() if a.action=='prepare' else run()
 except Exception as e:write(OUT/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
