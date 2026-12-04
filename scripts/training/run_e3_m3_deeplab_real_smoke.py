"""Bounded real-data E3 diagnostic; target access is image-only, no evaluation."""
import csv, hashlib, json, random, sys, traceback, warnings
from pathlib import Path
import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader
from src.data.e3_training_v1 import E3UnlabeledTargetDataset, ROOT
from src.data.geometric_augmentation import BASIC_GEOMETRY
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import SelfTrainingEngine, build_e3_data, initialize_student_from_d, _rng_state
from src.data_audit.e2_common import sha

OUT=ROOT/'experiments/e3_m3_deeplab_real_smoke_v1'
PROFILE='configs/protocols/current/uav_a_resnet50_imagenet_v1.json'
CANDIDATE=ROOT/'configs/protocols/current/e3_m3_ema_self_training_candidate_v1.json'
DATA=ROOT/'configs/protocols/current/e3_d237_a484_unlabeled_data_v1.json'
FROZEN=ROOT/'configs/protocols/current/e2_n237_deeplab_target_test_v1.json'

def write(name,obj):
 p=OUT/name; q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False));q.replace(p)

def equal(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.detach().cpu(),b.detach().cpu())
 if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
 if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b

def main():
 torch.set_num_threads(4);torch.manual_seed(17);np.random.seed(17);random.seed(17)
 if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
 c=json.loads(CANDIDATE.read_text());data=json.loads(DATA.read_text());proto=json.loads(FROZEN.read_text())
 runs={r['seed']:r for r in proto['runs'] if r['configuration']=='D'}
 if set(runs)!={17,42,123}:raise RuntimeError('D checkpoint registry mismatch')
 for r in runs.values():
  if sha(ROOT/r['checkpoint'])!=r['checkpoint_sha256']:raise RuntimeError('Checkpoint hash mismatch')
 target=E3UnlabeledTargetDataset(PROFILE,None,17)
 source,aug_target=build_e3_data(PROFILE,BASIC_GEOMETRY,17,m2_enabled=False)
 target_paths={str(p) for p,_ in target._allowed.values()}
 source_rows=source.base.data.rows
 source_paths={str((ROOT/row[key]).resolve()) for row in source_rows for key in ('img_path','mask_path')}
 allowed=target_paths|source_paths
 original_open=rasterio.open
 counts={'target_image_opens':0,'source_raster_opens':0,'denied':0,'denial_probe_passed':False}
 def guarded_open(path,*args,**kwargs):
  p=str(Path(path).resolve())
  if p not in allowed:
   counts['denied']+=1;raise PermissionError('Raster path outside source/target training allowlist: '+p)
  counts['target_image_opens' if p in target_paths else 'source_raster_opens']+=1
  return original_open(path,*args,**kwargs)
 rasterio.open=guarded_open
 aroot=(ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m').resolve()
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  path=Path(args[0]).resolve()
  if aroot in path.parents and str(path) not in target_paths:
   counts['denied']+=1;raise PermissionError('A domain non-training-image access forbidden: '+str(path))
 sys.addaudithook(audit)
 try:rasterio.open(aroot/'mask'/target.rows[0]['filename'])
 except PermissionError:counts['denial_probe_passed']=True
 else:raise RuntimeError('Target mask access guard failed')
 write('config.json',{'purpose':'four-update real-data smoke; not formal adaptation','D_checkpoints':runs,'target_manifest_sha256':data['target_manifest_sha256'],'source_manifest_sha256':data['source_manifest']['sha256'],'m3':c,'source_batch':8,'target_batch':8,'precision':'FP32','optimizer':'Adam new','lr':0.0001,'seed':17,'updates':4,'checkpoint_after':2,'histogram_confidence_bins':65536,'confidence_quantiles':'histogram bin center approximation, max error 1/131072','access_guard':'rasterio path allowlist and Python open audit A domain'})
 print('diagnostics starting',flush=True)
 results=[]
 for seed in (17,42,123):
  model,_=build_deeplabv3plus('resnet50');info=initialize_student_from_d(model,ROOT/runs[seed]['checkpoint'],runs[seed]['checkpoint_sha256'],'DeepLabV3Plus');model.cuda().eval()
  state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};rng=_rng_state()
  poshist=torch.zeros(65536,dtype=torch.int64,device='cuda');neghist=torch.zeros_like(poshist)
  valid_total=pos=keep_pos=keep_neg=tiles=0
  with torch.inference_mode():
   for batch in DataLoader(target,batch_size=4,shuffle=False,num_workers=0,generator=torch.Generator().manual_seed(17)):
    x=batch['image'].cuda();v=batch['valid'].cuda();prob=model(x).sigmoid();prediction=prob>=.5;conf=torch.maximum(prob,1-prob)
    vp=v&prediction;vn=v&~prediction;kp=vp&(conf>=.95);kn=vn&(conf>=.95)
    valid_total+=int(v.sum());pos+=int(vp.sum());keep_pos+=int(kp.sum());keep_neg+=int(kn.sum());tiles+=int(kp.flatten(1).any(1).sum())
    bins=(conf*65536).long().clamp_(max=65535)
    poshist+=torch.bincount(bins[vp],minlength=65536);neghist+=torch.bincount(bins[vn],minlength=65536)
  def quant(h):
   a=h.cpu().numpy();n=int(a.sum());cum=np.cumsum(a)
   return {str(q):float((np.searchsorted(cum,int(np.floor(q*(n-1)))+1)+.5)/65536) if n else None for q in (.05,.25,.5,.75,.95)}
  assert all(torch.equal(v.cpu(),state[k]) for k,v in model.state_dict().items()) and equal(rng,_rng_state())
  neg=valid_total-pos
  result={'seed':seed,'checkpoint':info,'valid_pixels':valid_total,'predicted_positive':pos,'predicted_positive_fraction':pos/valid_total,'predicted_negative':neg,'retained_positive':keep_pos,'retained_negative':keep_neg,'positive_retained_fraction_of_predicted_positive':keep_pos/pos if pos else None,'negative_retained_fraction_of_predicted_negative':keep_neg/neg if neg else None,'positive_retained_fraction_of_valid':keep_pos/valid_total,'negative_retained_fraction_of_valid':keep_neg/valid_total,'tiles_with_retained_positive':tiles,'positive_confidence_quantiles':quant(poshist),'negative_confidence_quantiles':quant(neghist),'model_and_rng_unchanged':True}
  results.append(result);write('initial_diagnostics.json',{'results':results,'quantile_resolution':1/65536,'access':counts});print('diagnostic done',seed,flush=True)
  del model,state,poshist,neghist;torch.cuda.empty_cache()
 print('four update smoke starting',flush=True)
 model,_=build_deeplabv3plus('resnet50');initialize_student_from_d(model,ROOT/runs[17]['checkpoint'],runs[17]['checkpoint_sha256'],'DeepLabV3Plus');model.cuda()
 optimizer=torch.optim.Adam(model.parameters(),lr=0.0001);engine=SelfTrainingEngine(model,optimizer,c)
 source.set_epoch(1);aug_target.set_epoch(1)
 rng=np.random.default_rng(17);source_order=rng.permutation(len(source)).tolist();target_order=rng.permutation(len(aug_target)).tolist();cursor={'source':0,'target':0,'epoch':1,'source_order':source_order,'target_order':target_order}
 def batch(ds,order,start):
  return torch.utils.data.default_collate([ds[i] for i in order[start:start+8]])
 def gpu(b):return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items()}
 records=[]
 def runstep():
  s=batch(source,cursor['source_order'],cursor['source']);t=batch(aug_target,cursor['target_order'],cursor['target']);cursor['source']+=8;cursor['target']+=8
  s=gpu(s);t=gpu(t);observed=[];bn=model.encoder.bn1
  before=int(bn.num_batches_tracked)
  def hook(mod,inputs,output):observed.append({'train':mod.training,'counter_after':int(mod.num_batches_tracked)})
  h=bn.register_forward_hook(hook)
  teacher_before=next(engine.teacher.model.parameters()).detach().clone()
  try: result=engine.step(s,t)
  finally:h.remove()
  expected=teacher_before*.99+next(model.parameters()).detach()*.01
  result['teacher_ema_check']=bool(torch.allclose(next(engine.teacher.model.parameters()).detach(),expected,atol=1e-7,rtol=1e-5))
  result['teacher_grad_absent']=all(p.grad is None and not p.requires_grad for p in engine.teacher.model.parameters())
  result['teacher_eval']=not engine.teacher.model.training;result['student_bn_forward_events']=observed;result['student_bn_counter_before']=before
  result['source_indices']=s['index'].tolist();result['target_indices']=t['index'].tolist();result['target_geometry']=t['geometry'].cpu().tolist()
  if len(observed)!=2 or not all(i['train'] for i in observed) or [i['counter_after'] for i in observed]!=[before+1,before+2] or not result['teacher_ema_check'] or not result['teacher_grad_absent'] or not result['teacher_eval']:raise RuntimeError('Mode/EMA invariant failed')
  records.append(result);write('updates.json',{'records':records,'access':counts});print('update',result['successful_updates'],'source',result['source_loss'],'target',result['target_loss'],'pos',result['pseudo_label_diagnostics']['retained_positive'],flush=True)
 for _ in range(2):runstep()
 checkpoint=OUT/'last.pt';engine.save(checkpoint,extra={'cursor':cursor,'records':records})
 saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
 del engine,optimizer,model;torch.cuda.empty_cache()
 model,_=build_deeplabv3plus('resnet50');model.cuda();optimizer=torch.optim.Adam(model.parameters(),lr=.0001);engine=SelfTrainingEngine(model,optimizer,c)
 extra=engine.restore(checkpoint)
 checks={'student':equal(engine.student.state_dict(),saved['student']),'teacher':equal(engine.teacher.model.state_dict(),saved['teacher']),'optimizer':equal(engine.optimizer.state_dict(),saved['optimizer']),'updates':engine.successful_updates==2,'cursor':equal(extra['cursor'],cursor),'rng':equal(_rng_state(),saved['rng']),'config':equal(engine.config,saved['config'])}
 if not all(checks.values()):raise RuntimeError('Restore mismatch: '+str(checks))
 cursor=extra['cursor'];records=extra['records'];write('restore.json',checks);print('restore verified',checks,flush=True)
 for _ in range(2):runstep()
 engine.save(checkpoint,extra={'cursor':cursor,'records':records})
 if engine.successful_updates!=4:raise RuntimeError('Wrong final updates')
 write('summary.json',{'status':'completed','diagnostics':'initial_diagnostics.json','updates':'updates.json','restore':checks,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'source_cursor':cursor['source'],'target_cursor':cursor['target'],'access':counts,'max_gpu_memory_bytes':torch.cuda.max_memory_allocated(),'note':'confidence is not accuracy; no validation or target masks accessed'})
 print('ALL_COMPLETED',flush=True)

if __name__=='__main__':
 try:main()
 except Exception as e:
  write('failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
