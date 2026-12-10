"""Resume verified E3 development groups independently, no target training labels."""
import csv,hashlib,json,random,sys,time,traceback,gc
from pathlib import Path
import numpy as np,rasterio,torch
from torch.utils.data import DataLoader,default_collate
from src.data.e3_training_v1 import ROOT,E3UnlabeledTargetDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY,sample_geometry
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.e2_training_v1 import E2TrainingDataset
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import SelfTrainingEngine,build_e3_data,initialize_student_from_d
from src.training.e3_classmix import ClassMixEngine
from src.training.exploratory import evaluate
from scripts.training.run_e3_deeplab_development import PROFILE,SPLIT,SPLIT_SHA,M2,bn_snapshot,bn_ok,write
from src.data_audit.e2_common import sha
OUT=ROOT/'experiments/e3_seed42_123_budget_400_continuation_v1';OLD=ROOT/'experiments/e3_deeplab_four_methods_three_seeds_v1';ORIG=ROOT/'experiments/e3_deeplab_single_seed_development_v1';CFG=ROOT/'configs/protocols/current/e3_deeplab_four_methods_development_v1.json'
def main():
 cfg=json.loads(CFG.read_text());registry=json.loads((OLD/'registry.json').read_text());prev=json.loads((OLD/'summary.json').read_text())
 if sha(CFG)!=registry['config_sha256'] or sha(SPLIT)!=SPLIT_SHA:raise ValueError('Frozen protocol/split mismatch')
 for k,h in cfg['source_code_sha256'].items():
  if sha(ROOT/k)!=h:raise ValueError('Original source hash mismatch '+k)
 torch.set_num_threads(4)
 target=E3UnlabeledTargetDataset(PROFILE,None,17);source,_=build_e3_data(PROFILE,BASIC_GEOMETRY,17,mode='source_only');raw=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m'
 trainpaths={str(p) for p,_ in target._allowed.values()};srcpaths={str((ROOT/r[k]).resolve()) for r in source.base.data.rows for k in ('img_path','mask_path')}; valnames=[r['filename'] for r in csv.DictReader(SPLIT.open()) if r['split_v1']=='val'];valpaths={str((raw/k/n).resolve()) for n in valnames for k in ('img','mask')}
 if len(valnames)!=71:raise ValueError('validation count mismatch')
 phase={'eval':False};counts={'target_train':0,'source':0,'validation':0,'denied':0};realopen=rasterio.open
 def guarded(path,*args,**kw):
  x=str(Path(path).resolve());allowed=trainpaths|srcpaths|(valpaths if phase['eval'] else set())
  if x not in allowed:counts['denied']+=1;raise PermissionError('Blocked raster '+x)
  counts['target_train' if x in trainpaths else 'source' if x in srcpaths else 'validation']+=1;return realopen(path,*args,**kw)
 rasterio.open=guarded
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  x=Path(args[0]).resolve();s=str(x)
  if raw.resolve() in x.parents and s not in trainpaths and not(phase['eval'] and s in valpaths):counts['denied']+=1;raise PermissionError('Blocked A-domain path '+s)
 sys.addaudithook(audit);pre=json.loads((ROOT/PROFILE).read_text())['preprocessing'];results={};failures={};audits={}
 for seed in (42,123):
  for group in 'ABCD':
   key=f'{group}_{seed}';path=OUT/group/f'seed{seed}';path.mkdir(parents=True,exist_ok=True)
   engine=opt=model=target_ds=source=None
   try:
    if (path/'summary.json').exists():
     previous=json.loads((path/'summary.json').read_text());last=path/'last.pt'
     if previous.get('successful_updates')==400 and sha(last)==previous['checkpoint_sha256']:results[key]=previous;print('REUSE',key,flush=True);continue
     raise ValueError('existing output not verifiable')
    p=OLD/group/f'seed{seed}';checkpoint=p/'last.pt';status=json.loads((p/'status.json').read_text());state=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True);extra=state['extra'];expected=registry['runs'][key]
    required={'source_epoch','target_epoch','source_pos','target_pos','source_order','target_order','source_rng','target_rng','mix_rng','history','source_trace','window','protocol_sha256','seed','method'}
    if not required<=extra.keys() or not {'python','numpy','torch','cuda'}<=state['rng'].keys() or any(k not in state for k in ('student','teacher','optimizer','scaler','successful_updates','config')):raise ValueError('Missing recovery state')
    if status['status']!='completed' or state['successful_updates']!=200 or status['successful_updates']!=200 or sha(checkpoint)!=expected['sha256'] or sha(checkpoint)!=status['checkpoint_sha256']:raise ValueError('Prior checkpoint/status/hash mismatch')
    if extra['protocol_sha256']!=sha(CFG) or extra['seed']!=seed or extra['method']!=group or len(extra['window']) or len(extra['source_trace'])!=1600:raise ValueError('Prior identity/cursor mismatch')
    if state['scaler'] is not None or any(float(x['step'])!=200 for x in state['optimizer']['state'].values()) or any(x['lr']!=.0001 for x in state['optimizer']['param_groups']):raise ValueError('Optimizer/scaler mismatch')
    ec=json.loads((ORIG/('A' if group=='A' else 'B' if group=='B' else 'C')/'config.json').read_text())['engine']
    if group=='D':ec=dict(ec,classmix_enabled=True,method='DACS-style binary ClassMix; simplified')
    if state['config']!=ec:raise ValueError('Engine config mismatch')
    initial=cfg['initial_D'][str(seed)];initialpath=ROOT/initial['path']
    if sha(initialpath)!=initial['sha256']:raise ValueError('Initial same-seed D checkpoint mismatch')
    auditrecord={'seed':seed,'method':group,'prior_checkpoint':str(checkpoint.relative_to(ROOT)),'prior_sha256':sha(checkpoint),'source_D_initial':initial,'original_protocol_sha256':sha(CFG),'student_teacher_optimizer':True,'global_rng':list(state['rng']),'sampler_rng':True,'mix_rng':True,'successful_updates':200,'scheduler':'none','scaler':'none','cursor':{k:extra[k] for k in ('source_epoch','source_pos','target_epoch','target_pos')}};audits[key]=auditrecord;write(path/'resume_audit.json',auditrecord);del state
    m2path=ORIG/'m2_enabled.json' if group=='B' else M2
    if group=='B' and sha(m2path)!=json.loads((ORIG/'B/config.json').read_text())['m2_config_sha256']:raise ValueError('M2 mismatch')
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);np.random.seed(seed)
    source,target_ds=build_e3_data(PROFILE,BASIC_GEOMETRY,seed,m2_config_path=m2path,m2_enabled=group=='B',mode='self_training' if group in 'CD' else 'source_only')
    if target_ds is not None:target_ds.seed=100*seed+2
    model,_=build_deeplabv3plus('resnet50');initialize_student_from_d(model,initialpath,initial['sha256'],'DeepLabV3Plus');model.cuda();opt=torch.optim.Adam(model.parameters(),lr=.0001);mixrng=np.random.default_rng(100*seed+17)
    engine=ClassMixEngine(model,opt,ec,mixrng) if group=='D' else SelfTrainingEngine(model,opt,ec)
    # Resume own interrupted continuation only if its run identity is verified.
    resume=path/'last.pt' if (path/'last.pt').exists() else checkpoint;cursor=engine.restore(resume)
    if cursor['protocol_sha256']!=sha(CFG) or cursor['seed']!=seed or cursor['method']!=group or not 200<=engine.successful_updates<=400:raise ValueError('Resume identity mismatch')
    srng=np.random.default_rng();srng.bit_generator.state=cursor['source_rng'];trng=np.random.default_rng();trng.bit_generator.state=cursor['target_rng'];mixrng.bit_generator.state=cursor['mix_rng'];bn=bn_snapshot(model);t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
    def batch(ds,prefix,rng):
     pieces=[];indices=[]
     for _ in range(8):
      if cursor[prefix+'_pos']==len(cursor[prefix+'_order']):cursor[prefix+'_epoch']+=1;cursor[prefix+'_pos']=0;cursor[prefix+'_order']=rng.permutation(len(ds)).tolist()
      epoch=cursor[prefix+'_epoch'];idx=cursor[prefix+'_order'][cursor[prefix+'_pos']];cursor[prefix+'_pos']+=1;ds.set_epoch(epoch);pieces.append(ds[idx]);indices.append((epoch,idx))
     return default_collate(pieces),indices
    def gpu(b):return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items() if k!='matching'}
    print('START',key,engine.successful_updates,flush=True)
    while engine.successful_updates<400:
     sb,si=batch(source,'source',srng);tb=None
     if target_ds is not None:tb,_=batch(target_ds,'target',trng)
     cursor['source_trace'].extend([[e,i,*map(int,sample_geometry(seed,e,i))] for e,i in si]);r=engine.step(gpu(sb),gpu(tb) if tb is not None else None)
     if not bn_ok(model,bn) or any(m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm)):raise RuntimeError('BN invariant')
     cursor['window'].append(r);step=engine.successful_updates
     if step%50==0:
      w=cursor['window'];pseud=[x['pseudo_label_diagnostics'] for x in w if x['pseudo_label_diagnostics'] is not None];rec={'updates':step,'source_loss_mean':sum(x['source_loss'] for x in w)/len(w),'target_loss_mean':sum(x['target_loss'] for x in w)/len(w),'teacher_valid':sum(x['valid_pixels'] for x in pseud),'retained_positive':sum(x['retained_positive'] for x in pseud),'retained_negative':sum(x['retained_negative'] for x in pseud),'bn_unchanged':True}
      cursor['history'].append(rec);cursor['window']=[];cursor.update(source_rng=srng.bit_generator.state,target_rng=trng.bit_generator.state,mix_rng=mixrng.bit_generator.state);engine.save(path/'last.pt',extra=cursor);write(path/'history.json',cursor['history']);write(path/'status.json',{'status':'training','step':step,'checkpoint_sha256':sha(path/'last.pt')});print('UPDATE',key,json.dumps(rec),flush=True)
    trace=hashlib.sha256(json.dumps(cursor['source_trace'],separators=(',',':')).encode()).hexdigest();phase['eval']=True;val=FormalUAVDataset(SPLIT,raw,'val',pre);ds=E2TrainingDataset(ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json','D',pre,None,17)
    def ev(ds):return evaluate(model,DataLoader(ds,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce')
    e400={'validation':ev(val),'source_original':ev(ds),'validation_samples':len(val),'source_samples':len(ds),'endpoint':'student','no_augmentation_or_M2':True};phase['eval']=False
    result={'seed':seed,'method':group,'successful_updates':400,'evaluation_200':prev['runs'][key]['evaluation'],'evaluation_400':e400,'source_trace_sha256':trace,'checkpoint_sha256':sha(path/'last.pt'),'elapsed_seconds':time.monotonic()-t0,'peak_allocated_bytes':torch.cuda.max_memory_allocated()};write(path/'evaluation_400.json',e400);write(path/'summary.json',result);write(path/'status.json',{'status':'completed','step':400,'checkpoint_sha256':result['checkpoint_sha256']});results[key]=result;print('COMPLETED',key,e400['validation']['confusion']['metrics']['iou'],flush=True)
   except Exception as e:
    phase['eval']=False;failures[key]={'exception':repr(e),'traceback':traceback.format_exc()};write(path/'failure.json',failures[key]);print('FAILED',key,repr(e),flush=True)
   finally:
    engine=opt=model=target_ds=source=None
    gc.collect();torch.cuda.empty_cache()
  traces={results[f'{g}_{seed}']['source_trace_sha256'] for g in 'ABCD' if f'{g}_{seed}' in results};print('SEED_TRACE',seed,'consistent',len(traces)==1,'completed',sum(f'{g}_{seed}' in results for g in 'ABCD'),flush=True)
 write(OUT/'summary.json',{'status':'completed' if not failures else 'partial','groups':results,'failures':failures,'audits':audits,'access':counts,'runner_sha256':sha(Path(__file__)),'config_sha256':sha(OUT/'config.json')});print('ALL_DONE',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:write(OUT/'fatal_failure.json',{'exception':repr(e),'traceback':traceback.format_exc()});raise
