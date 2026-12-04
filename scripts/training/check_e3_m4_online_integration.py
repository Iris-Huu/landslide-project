"""Bounded online M4/EMA GPU integration; training-pool data only."""
import hashlib,json,random,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import rasterio,torch
from torch.utils.data import default_collate
from src.data.e3_training_v1 import ROOT,E3LabeledSourceDataset
from src.data.e3_m4_target import M4TargetDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import initialize_student_from_d,_rng_state
from src.training.e3_m4_online import M4EMAEngine,OnlineSAMRefiner,release_sam_global_autocast
from src.training.e3_sam31_checkpoint import complete_rope_state
from src.training.e3_sam31_session import fix_session_init_compatibility
from src.data_audit.e2_common import sha
from sam3.model_builder import build_sam3_multiplex_video_predictor
OUT=ROOT/'experiments/e3_m4_online_integration_smoke_v1';CONFIG=ROOT/'configs/protocols/current/e3_m4_online_integration_candidate_v1.json';SAMCFG=ROOT/'configs/protocols/current/e3_m4_sam31_box_candidate_v1.json';ASSETS=Path('/root/autodl-tmp/sam3_m4_assets');PROFILE='configs/protocols/current/uav_a_resnet50_imagenet_v1.json'

def write(name,value):
 p=OUT/name;q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');q.replace(p)

def equal(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.detach().cpu(),b.detach().cpu())
 if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
 if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b

def digest(module):
 h=hashlib.sha256()
 for n,v in sorted(module.state_dict().items()):
  x=v.detach().contiguous().reshape(-1).cpu();h.update(n.encode());h.update(str(x.dtype).encode());h.update(x.view(torch.uint8).numpy().tobytes())
 return h.hexdigest()

def ema_check(before,student,teacher,decay):
 sp=dict(student.named_parameters());sb=dict(student.named_buffers());tp=dict(teacher.model.named_parameters());tb=dict(teacher.model.named_buffers())
 for category,source,target in [('parameters',sp,tp),('buffers',sb,tb)]:
  for n,a in target.items():
   b=before[category][n].to(a.device);x=source[n].detach()
   if a.is_floating_point():
    expected=b*decay+x*(1-decay)
    if not torch.allclose(a,expected,rtol=1e-5,atol=1e-7):return False
   elif not torch.equal(a,x):return False
 return True

def main():
 t0=time.perf_counter();cfg=json.loads(CONFIG.read_text());samcfg=json.loads(SAMCFG.read_text())
 for n,h in cfg['source_sha256'].items():
  if sha(ROOT/n)!=h:raise ValueError('Source hash mismatch '+n)
 weights=ASSETS/samcfg['checkpoint'];repo=ASSETS/'sam3'
 if weights.stat().st_size!=samcfg['checkpoint_size_bytes'] or sha(weights)!=samcfg['official_sha256_expected']:raise ValueError('SAM weight mismatch')
 if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=samcfg['official_code_commit']:raise ValueError('SAM code mismatch')
 if sha(ROOT/cfg['initial_D']['path'])!=cfg['initial_D']['sha256']:raise ValueError('D checkpoint mismatch')
 torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.set_num_threads(4);torch.manual_seed(17);torch.cuda.manual_seed_all(17);np.random.seed(17);random.seed(17);torch.cuda.reset_peak_memory_stats()
 source=E3LabeledSourceDataset(PROFILE,BASIC_GEOMETRY,17);source.set_epoch(1);target=M4TargetDataset(PROFILE,BASIC_GEOMETRY,1702);target.set_epoch(1)
 if len(cfg['fixed_targets'])!=8:raise ValueError('Expected eight fixed targets')
 for z in cfg['fixed_targets']:
  if target.base.rows[z['index']]['filename']!=z['filename'] or target.base.rows[z['index']]['img_sha256']!=z['image_sha256']:raise ValueError('Fixed target mismatch')
 allow_target={str((ROOT/target.base.rows[z['index']]['img_path']).resolve()) for z in cfg['fixed_targets']};allow_source={str((ROOT/r[k]).resolve()) for r in source.data.rows for k in ('img_path','mask_path')};root_a=(ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m').resolve();original=rasterio.open;access={'target':0,'source':0,'denied':0,'mask_probe':False}
 def guarded(path,*args,**kw):
  p=str(Path(path).resolve())
  if p not in allow_target|allow_source:access['denied']+=1;raise PermissionError('Blocked raster '+p)
  access['target' if p in allow_target else 'source']+=1;return original(path,*args,**kw)
 rasterio.open=guarded
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  p=Path(args[0]).resolve()
  if root_a in p.parents and str(p) not in allow_target:access['denied']+=1;raise PermissionError('Blocked A domain nonselected image or label')
 sys.addaudithook(audit)
 try:rasterio.open(root_a/'mask'/cfg['fixed_targets'][0]['filename'])
 except PermissionError:access['mask_probe']=True
 else:raise RuntimeError('Mask guard failed')
 student,_=build_deeplabv3plus('resnet50');initialize_student_from_d(student,ROOT/cfg['initial_D']['path'],cfg['initial_D']['sha256'],'DeepLabV3Plus');student.cuda()
 loads=[];origin_load=torch.nn.Module.load_state_dict
 def guarded_load(module,state,*args,**kwargs):
  if module.__class__.__name__!='Sam3MultiplexTrackingWithInteractivity':return origin_load(module,state,*args,**kwargs)
  augmented,derived=complete_rope_state(module,state);r=origin_load(module,augmented,strict=True);actual=module.state_dict();unequal=[n for n,v in augmented.items() if not torch.equal(actual[n].detach().cpu(),v.detach().cpu())]
  loads.append({'original_keys':len(state),'derived_buffers':len(derived),'verified_keys':len(augmented),'unequal':unequal,'missing':list(r.missing_keys),'unexpected':list(r.unexpected_keys)})
  if unequal or r.missing_keys or r.unexpected_keys:raise ValueError('SAM strict value verification failed')
  return r
 if torch.is_autocast_enabled('cuda'):raise RuntimeError('Caller-owned CUDA autocast must be disabled before SAM construction')
 torch.nn.Module.load_state_dict=guarded_load
 try:predictor=build_sam3_multiplex_video_predictor(checkpoint_path=str(weights),compile=False,use_fa3=False)
 finally:torch.nn.Module.load_state_dict=origin_load
 if len(loads)!=1:raise RuntimeError('SAM loader audit missing')
 # Upstream constructor leaves a global bf16 autocast context entered. Exit it:
 # predictor.add_prompt supplies its own bf16 context; student/teacher remain FP32.
 release_sam_global_autocast(predictor)
 if torch.is_autocast_enabled('cuda'):raise RuntimeError('Global CUDA autocast must be disabled')
 session_fix=fix_session_init_compatibility(predictor);refiner=OnlineSAMRefiner(predictor,tau=cfg['sam_tau'],min_area=cfg['min_component_pixels']);sam_hash_before=digest(predictor.model)
 ec=json.loads((ROOT/'configs/protocols/current/e3_m3_ema_self_training_candidate_v1.json').read_text());ec.update(m4_enabled=True,freeze_student_batchnorm=True,m4_tau=cfg['sam_tau'],m4_min_area=cfg['min_component_pixels'],m4_tau_status='candidate_for_integration_check_not_frozen')
 opt=torch.optim.Adam(student.parameters(),lr=cfg['lr']);engine=M4EMAEngine(student,opt,ec,refiner)
 def batch(ds,idx):return default_collate([ds[i] for i in idx])
 def gpu(b):return {k:v.cuda() if torch.is_tensor(v) and k not in ('raw_rgb','raw_valid','geometry','index') else v for k,v in b.items()}
 src_batches=[batch(source,cfg['source_indices'][:2]),batch(source,cfg['source_indices'][2:])];targets=[batch(target,[z['index'] for z in cfg['fixed_targets'][:4]]),batch(target,[z['index'] for z in cfg['fixed_targets'][4:]])]
 student_before=digest(student)
 def step(i):
  before={'parameters':{n:v.detach().cpu().clone() for n,v in engine.teacher.model.named_parameters()},'buffers':{n:v.detach().cpu().clone() for n,v in engine.teacher.model.named_buffers()}}
  out=engine.step(gpu(src_batches[i]),gpu(targets[i]));out['ema_all_parameters_and_buffers_match']=ema_check(before,student,engine.teacher,.99);out['teacher_no_grad']=all(p.grad is None and not p.requires_grad for p in engine.teacher.model.parameters());out['teacher_eval']=not engine.teacher.model.training;out['student_gradient_finite']=all(torch.isfinite(p.grad).all().item() for p in student.parameters() if p.grad is not None);out['autocast_disabled_after_step']=not torch.is_autocast_enabled('cuda');out['target_ids']=targets[i]['sample_id'];out['target_geometry']=targets[i]['geometry'].tolist()
  if not all(out[k] for k in ('ema_all_parameters_and_buffers_match','teacher_no_grad','teacher_eval','student_gradient_finite','autocast_disabled_after_step')):raise RuntimeError('Step invariant failed')
  print('STEP',out['successful_updates'],'source_loss',out['source_loss'],'target_loss',out['target_loss'],'pseudo',out['pseudo_label_diagnostics'],flush=True);return out
 first=step(0);first_update_changed=digest(student)!=student_before
 if not first_update_changed:raise RuntimeError('Student did not update')
 cp=OUT/'last.pt';engine.save(cp,extra={'source_cursor':2,'target_cursor':4,'target_indices':[z['index'] for z in cfg['fixed_targets']],'source_indices':cfg['source_indices']});saved=torch.load(cp,map_location='cpu',weights_only=False)
 second=step(1);state_ref={'student':digest(student),'teacher':digest(engine.teacher.model),'optimizer':opt.state_dict(),'rng':_rng_state()};import copy;state_ref['optimizer']=copy.deepcopy(state_ref['optimizer']);
 extra=engine.restore(cp);state_checks={'student':equal(student.state_dict(),saved['student']),'teacher':equal(engine.teacher.model.state_dict(),saved['teacher']),'optimizer':equal(opt.state_dict(),saved['optimizer']),'updates':engine.successful_updates==1,'rng':equal(_rng_state(),saved['rng']),'cursor':extra['source_cursor']==2 and extra['target_cursor']==4 and extra['target_indices']==[z['index'] for z in cfg['fixed_targets']]}
 if not all(state_checks.values()):raise RuntimeError('Restore state mismatch '+str(state_checks))
 replay=step(1);replay_checks={'student_exact':digest(student)==state_ref['student'],'teacher_exact':digest(engine.teacher.model)==state_ref['teacher'],'optimizer_exact':equal(opt.state_dict(),state_ref['optimizer']),'rng_exact':equal(_rng_state(),state_ref['rng']),'loss_and_diagnostics_exact':equal(second,replay),'updates_exact':engine.successful_updates==2}
 if not all(replay_checks.values()):raise RuntimeError('Next step replay mismatch '+str(replay_checks))
 sam_hash_after=digest(predictor.model);sam_same=sam_hash_before==sam_hash_after and not predictor.model.training and all(not p.requires_grad and p.grad is None for p in predictor.model.parameters())
 if not sam_same:raise RuntimeError('SAM state changed')
 engine.save(cp,extra={'source_cursor':4,'target_cursor':8,'target_indices':[z['index'] for z in cfg['fixed_targets']],'source_indices':cfg['source_indices']})
 write('summary.json',{'status':'completed','scope':'two successful updates and restored step2 replay; no formal training','config_sha256':sha(CONFIG),'weights_sha256':sha(weights),'sam_code_commit':samcfg['official_code_commit'],'sam_load':loads,'sam_frozen_state_sha256':sam_hash_after,'sam_unchanged':sam_same,'student_changed':first_update_changed,'first':first,'second':second,'restored_second':replay,'restore_checks':state_checks,'replay_checks':replay_checks,'final_successful_updates':engine.successful_updates,'sam_session_fix':session_fix,'sam_global_autocast_context_exited':True,'deterministic_algorithms':True,'cublas_workspace_config':':4096:8','access':access,'torch_version':torch.__version__,'device':torch.cuda.get_device_name(0),'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'seconds':time.perf_counter()-t0,'checkpoint_sha256':sha(cp),'tau_status':'0.5 integration candidate only; not frozen','geometry':'exact flips and 90 degree turns; no crop or interpolation'})
 print('ALL_COMPLETED',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:write('failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
