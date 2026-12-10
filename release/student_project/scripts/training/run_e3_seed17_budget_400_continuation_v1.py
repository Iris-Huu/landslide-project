"""Continue four hash-verified original E3 seed17 200-step runs to 400."""
import csv, hashlib, json, random, sys, time, traceback
from pathlib import Path
import numpy as np
import rasterio, torch
from torch.utils.data import DataLoader,default_collate
from src.data.e3_training_v1 import ROOT,E3UnlabeledTargetDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY,sample_geometry
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.e2_training_v1 import E2TrainingDataset
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import SelfTrainingEngine,build_e3_data,initialize_student_from_d
from src.training.e3_classmix import ClassMixEngine
from src.training.exploratory import evaluate
from scripts.training.run_e3_deeplab_development import PROFILE,D,D_SHA,SPLIT,SPLIT_SHA,M2,bn_snapshot,bn_ok,write
from src.data_audit.e2_common import sha
OUT=ROOT/'experiments/e3_seed17_budget_400_continuation_v1'
OLD=ROOT/'experiments/e3_deeplab_single_seed_development_v1'; CLASS=ROOT/'experiments/e3_deeplab_classmix_development_v1'

def main():
 config=json.loads((OUT/'config.json').read_text());rootprior=json.loads((OLD/'config.json').read_text());classprior=json.loads((CLASS/'config.json').read_text())
 for obj in (rootprior,classprior):
  for p,h in obj['source_code_sha256'].items():
   if sha(ROOT/p)!=h:raise RuntimeError('Source hash mismatch '+p)
 if sha(D)!=D_SHA or sha(SPLIT)!=SPLIT_SHA:raise RuntimeError('Initial D or split hash mismatch')
 audit={}
 for group,entry in config['groups'].items():
  prior=ROOT/entry['prior'];c=json.loads((prior/'config.json').read_text());status=json.loads((prior/'status.json').read_text()); cp=prior/'last.pt'
  state=torch.load(cp,map_location='cpu',weights_only=False,mmap=True);extra=state['extra']
  required={'source_epoch','target_epoch','source_pos','target_pos','source_order','target_order','source_rng','target_rng','history','source_trace','window'} | ({'mix_rng'} if group=='D' else set())
  if not required<=extra.keys() or not {'python','numpy','torch','cuda'}<=state['rng'].keys() or any(k not in state for k in ('student','teacher','optimizer','scaler','successful_updates','config')):raise RuntimeError('Missing resume state '+group)
  if state['successful_updates']!=200 or status['successful_updates']!=200 or status['status']!='completed' or sha(cp)!=status['checkpoint_sha256']:raise RuntimeError('Invalid prior status/hash '+group)
  if state['config']!=c['engine'] or state['scaler'] is not None or c['initial_sha256']!=D_SHA or c['learning_rate']!=.0001 or c['precision']!='FP32':raise RuntimeError('Inconsistent settings '+group)
  if group!='D' and sha(prior/'config.json')!=rootprior['groups'][group]:raise RuntimeError('Prior config hash mismatch '+group)
  if group=='D' and not state['config'].get('classmix_enabled'):raise RuntimeError('ClassMix missing')
  if len(extra['window']) or len(extra['source_trace'])!=1600:raise RuntimeError('Unexpected saved cursor '+group)
  if not all(float(x['step'])==200 for x in state['optimizer']['state'].values()):raise RuntimeError('Optimizer not at 200 '+group)
  audit[group]={'name':entry['name'],'original_configuration_sha256':sha(prior/'config.json'),'checkpoint':str(cp.relative_to(ROOT)),'checkpoint_sha256':sha(cp),'steps':200,'source_cursor':{k:extra[k] for k in ('source_epoch','source_pos','target_epoch','target_pos')},'rng':list(state['rng']),'mix_rng_present':'mix_rng' in extra,'scheduler':'none in original fixed-lr protocol','scaler':'none FP32','original_initial_sha256':c['initial_sha256']}
  del state
 write(OUT/'resume_audit.json',{'status':'verified','groups':audit,'source_code_sha256':rootprior['source_code_sha256'],'classmix_source_code_sha256':classprior['source_code_sha256'],'runner_sha256':sha(Path(__file__)),'config_sha256':sha(OUT/'config.json')})
 torch.set_num_threads(4)
 target=E3UnlabeledTargetDataset(PROFILE,None,17);raw=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m';trainpaths={str(p) for p,_ in target._allowed.values()}
 source_probe,_=build_e3_data(PROFILE,BASIC_GEOMETRY,17,mode='source_only');sourcepaths={str((ROOT/r[k]).resolve()) for r in source_probe.base.data.rows for k in ('img_path','mask_path')}
 valnames=[r['filename'] for r in csv.DictReader(SPLIT.open()) if r['split_v1']=='val'];valpaths={str((raw/k/n).resolve()) for n in valnames for k in ('img','mask')}
 if len(valnames)!=71:raise ValueError('Wrong validation count')
 phase={'evaluation':False};counts={'target_train':0,'source':0,'validation':0,'denied':0}; original=rasterio.open
 def guarded(path,*args,**kwargs):
  x=str(Path(path).resolve());allowed=trainpaths|sourcepaths|(valpaths if phase['evaluation'] else set())
  if x not in allowed:counts['denied']+=1;raise PermissionError('Blocked raster '+x)
  counts['target_train' if x in trainpaths else 'source' if x in sourcepaths else 'validation']+=1;return original(path,*args,**kwargs)
 rasterio.open=guarded
 def audit_open(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  path=Path(args[0]).resolve();s=str(path)
  if raw.resolve() in path.parents and s not in trainpaths and not(phase['evaluation'] and s in valpaths):counts['denied']+=1;raise PermissionError('Blocked A-domain path '+s)
 sys.addaudithook(audit_open)
 pre=json.loads((ROOT/PROFILE).read_text())['preprocessing'];results={}
 for group,entry in config['groups'].items():
  groupdir=OUT/group;groupdir.mkdir(exist_ok=True);prior=ROOT/entry['prior'];c=json.loads((prior/'config.json').read_text());m2path=OLD/'m2_enabled.json' if group=='B' else M2
  if sha(m2path)!=c['m2_config_sha256']:raise ValueError('M2 mismatch '+group)
  torch.manual_seed(17);torch.cuda.manual_seed_all(17);random.seed(17);np.random.seed(17)
  source,target_ds=build_e3_data(PROFILE,BASIC_GEOMETRY,17,m2_config_path=m2path,m2_enabled=c['m2_enabled'],mode=c['engine']['mode'])
  if target_ds is not None:target_ds.seed=1702
  model,_=build_deeplabv3plus('resnet50');initialize_student_from_d(model,D,D_SHA,'DeepLabV3Plus');model.cuda();opt=torch.optim.Adam(model.parameters(),lr=.0001)
  mixrng=np.random.default_rng(1717);engine=ClassMixEngine(model,opt,c['engine'],mixrng) if group=='D' else SelfTrainingEngine(model,opt,c['engine'])
  cursor=engine.restore(prior/'last.pt');srng=np.random.default_rng();srng.bit_generator.state=cursor['source_rng'];trng=np.random.default_rng();trng.bit_generator.state=cursor['target_rng']
  if group=='D':mixrng.bit_generator.state=cursor['mix_rng']
  bn=bn_snapshot(model);t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
  def batch(ds,prefix,rng):
   pieces=[];indices=[]
   for _ in range(8):
    if cursor[prefix+'_pos']==len(cursor[prefix+'_order']):cursor[prefix+'_epoch']+=1;cursor[prefix+'_pos']=0;cursor[prefix+'_order']=rng.permutation(len(ds)).tolist()
    epoch=cursor[prefix+'_epoch'];idx=cursor[prefix+'_order'][cursor[prefix+'_pos']];cursor[prefix+'_pos']+=1;ds.set_epoch(epoch);pieces.append(ds[idx]);indices.append((epoch,idx))
   return default_collate(pieces),indices
  def gpu(b):return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items() if k!='matching'}
  print('START',group,engine.successful_updates,flush=True)
  while engine.successful_updates<400:
   sb,si=batch(source,'source',srng);tb=None
   if target_ds is not None:tb,_=batch(target_ds,'target',trng)
   cursor['source_trace'].extend([[e,i,*map(int,sample_geometry(17,e,i))] for e,i in si]);r=engine.step(gpu(sb),gpu(tb) if tb is not None else None)
   if not bn_ok(model,bn):raise RuntimeError('BN stats changed '+group)
   cursor['window'].append(r);step=engine.successful_updates
   if step%50==0:
    w=cursor['window'];p=[x['pseudo_label_diagnostics'] for x in w if x['pseudo_label_diagnostics'] is not None]
    rec={'updates':step,'source_loss_mean':sum(x['source_loss'] for x in w)/len(w),'target_loss_mean':sum(x['target_loss'] for x in w)/len(w),'teacher_valid':sum(x['valid_pixels'] for x in p),'retained_positive':sum(x['retained_positive'] for x in p),'retained_negative':sum(x['retained_negative'] for x in p),'bn_unchanged':True}
    cursor['history'].append(rec);cursor['window']=[];cursor.update(source_rng=srng.bit_generator.state,target_rng=trng.bit_generator.state)
    if group=='D':cursor['mix_rng']=mixrng.bit_generator.state
    engine.save(groupdir/'last.pt',extra=cursor);write(groupdir/'history.json',cursor['history']);write(groupdir/'status.json',{'status':'training','step':step,'checkpoint_sha256':sha(groupdir/'last.pt')});print('UPDATE',group,json.dumps(rec),flush=True)
  trace=hashlib.sha256(json.dumps(cursor['source_trace'],separators=(',',':')).encode()).hexdigest()
  phase['evaluation']=True;val=FormalUAVDataset(SPLIT,raw,'val',pre);ds=E2TrainingDataset(ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json','D',pre,None,17)
  def ev(ds):return evaluate(model,DataLoader(ds,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce')
  e400={'validation':ev(val),'source_original':ev(ds),'validation_samples':len(val),'source_samples':len(ds),'endpoint':'student','no_augmentation_or_M2':True};phase['evaluation']=False
  write(groupdir/'evaluation_400.json',e400);result={'name':entry['name'],'evaluation_200':json.loads((prior/'evaluation.json').read_text()),'evaluation_400':e400,'source_trace_sha256':trace,'checkpoint_sha256':sha(groupdir/'last.pt'),'elapsed_seconds':time.monotonic()-t0,'peak_allocated_bytes':torch.cuda.max_memory_allocated()};write(groupdir/'summary.json',result);write(groupdir/'status.json',{'status':'completed','step':400,'checkpoint_sha256':result['checkpoint_sha256']});results[group]=result
  print('COMPLETED',group,'val_iou',e400['validation']['confusion']['metrics']['iou'],flush=True)
  del engine,opt,model,source,target_ds;torch.cuda.empty_cache()
 if len({v['source_trace_sha256'] for v in results.values()})!=1:raise RuntimeError('400-step source traces mismatch')
 write(OUT/'summary.json',{'status':'completed','groups':results,'same_source_trace_all_groups':True,'access':counts});print('ALL_COMPLETED',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:write(OUT/'failure.json',{'exception':repr(e),'traceback':traceback.format_exc()});raise
