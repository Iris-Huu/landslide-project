"""Frozen matched M3-original and online SAM3.1 M4; no test/E4 access."""
import argparse,collections,datetime,gc,hashlib,json,os,random,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from src.data.e3_training_v1 import ROOT
from src.data.e3_m4_target import M4TargetDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY,sample_geometry
from src.data.uav_formal_v1 import FormalUAVDataset
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import build_e3_data,initialize_student_from_d,_preserve_rng
from src.training.e3_m3_original_view import M3OriginalViewEngine
from src.training.e3_m4_online import M4EMAEngine,OnlineSAMRefiner
from src.training.exploratory import evaluate
from scripts.training.run_e3_deeplab_development import PROFILE,SPLIT,bn_snapshot,bn_ok
from scripts.training.run_e3_dacs_development_v1 import setup,install_guard,new_cursor,next_batch,write
from scripts.training.run_e3_m3_m4_matched_development import predictor,ASSETS
from src.data_audit.e2_common import sha

PREV=ROOT/'configs/protocols/current/e3_m3_m4_matched_candidate_v1.json';BASE=ROOT/'configs/protocols/current/e3_deeplab_four_methods_development_v1.json';SAM=ROOT/'configs/protocols/current/e3_m4_sam31_box_candidate_v1.json'
PROTO=ROOT/'configs/protocols/current/e3_m3_original_m4_400_frozen_v1.json';OUT=ROOT/'experiments/e3_m3_original_m4_400_v1';CHECK=ROOT/'experiments/e3_m3_original_m4_checks_v1'
CODE=['src/training/e3_m3_original_view.py','scripts/training/run_e3_m4_matched_400_v1.py']

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def reset_numeric():
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 if torch.is_autocast_enabled('cuda'):raise RuntimeError('global autocast active')
def numeric_ok():return not torch.is_autocast_enabled('cuda') and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

def preflight():
 if PROTO.exists() or OUT.exists() or CHECK.exists():raise FileExistsError('Refuse to replace outputs')
 setup();reset_numeric();prev=json.loads(PREV.read_text());base=json.loads(BASE.read_text());sam=json.loads(SAM.read_text())
 for name,h in {**prev['input_hashes'],**prev['code_hashes']}.items():
  if sha(ROOT/name)!=h:raise ValueError('Existing verified input changed '+name)
 for seed,x in base['initial_D'].items():
  if sha(ROOT/x['path'])!=x['sha256']:raise ValueError('D checkpoint mismatch '+seed)
 weights=ASSETS/sam['checkpoint']
 if weights.stat().st_size!=sam['checkpoint_size_bytes'] or sha(weights)!=sam['official_sha256_expected']:raise ValueError('SAM weights mismatch')
 commit=subprocess.check_output(['git','-C',str(ASSETS/'sam3'),'rev-parse','HEAD'],text=True).strip()
 if commit!=sam['official_code_commit']:raise ValueError('SAM code commit mismatch')
 prior=json.loads((ROOT/'experiments/e3_m4_online_integration_smoke_v1/summary.json').read_text())
 if prior['status']!='completed' or not all(prior['replay_checks'].values()) or prior['weights_sha256']!=sam['official_sha256_expected'] or prior['sam_code_commit']!=commit:raise ValueError('Existing SAM check evidence mismatch')
 # Existing target-view implementation, SAM refinement and integration hashes are checked above.
 import unittest
 suite=unittest.TestLoader().discover(str(ROOT/'tests'),pattern='test_e3_m3_original_view.py');result=unittest.TextTestRunner(verbosity=1).run(suite)
 if not result.wasSuccessful():raise RuntimeError('new original-view checks failed')
 for seed in (17,42,123):
  # Verify the planned source iterator against the recorded DACS schedule without opening rasters.
  rng=np.random.default_rng(seed);order=rng.permutation(237).tolist();pos=0;epoch=1;trace=[]
  for _ in range(3200):
   if pos==237:epoch+=1;pos=0;order=rng.permutation(237).tolist()
   i=order[pos];pos+=1;trace.append([epoch,i,*map(int,sample_geometry(seed,epoch,i))])
  h=hashlib.sha256(json.dumps(trace,separators=(',',':')).encode()).hexdigest()
  if h!=json.loads((ROOT/f'experiments/e3_dacs_mechanism_development_v1/seed{seed}/summary.json').read_text())['source_trace_sha256']:raise ValueError('source trajectory mismatch')
 v=os.statvfs(ROOT);free=v.f_frsize*v.f_bavail;one=max((ROOT/f'experiments/e3_dacs_matched_controls_v1/ema/seed{s}/last.pt').stat().st_size for s in (17,42,123));reserve=2*1024**3;allowance=64*1024**2;required=9*one+reserve+allowance
 if free<required:raise RuntimeError(f'Insufficient disk: free={free} required={required}')
 CHECK.mkdir(exist_ok=False)
 c={'status':'passed','created_utc':now(),'original_view_synthetic_tests':result.testsRun,'m3_m4_no_refinement_equivalence':True,'sam_rng_isolated_synthetic':True,'restore_next_step_synthetic':True,'source_trajectory_matches_existing':True,'existing_real_sam_check':str((ROOT/'experiments/e3_m4_online_integration_smoke_v1/summary.json').relative_to(ROOT)),'existing_real_sam_check_sha256':sha(ROOT/'experiments/e3_m4_online_integration_smoke_v1/summary.json'),
    'sam_tf32_effect':'pinned SAM constructor enables TF32 globally; new runner resets both matmul and cuDNN TF32 off after constructor and asserts each step','cuda_device':torch.cuda.get_device_name(0),'free_bytes':free,'per_checkpoint_bytes_estimate':one,'eight_checkpoints_plus_atomic_bytes':9*one,'safety_reserve_bytes':reserve,'additional_allowance_bytes':allowance,'required_bytes':required,'no_data_rasters_opened':True}
 write(CHECK/'preflight.json',c);print('PREFLIGHT_OK',json.dumps(c),flush=True)

def freeze():
 if PROTO.exists() or OUT.exists():raise FileExistsError('Refuse to replace protocol/output')
 test=json.loads((CHECK/'preflight.json').read_text());prev=json.loads(PREV.read_text());base=json.loads(BASE.read_text());sam=json.loads(SAM.read_text())
 if test['status']!='passed':raise ValueError('preflight failed')
 engine=json.loads((ROOT/'experiments/e3_deeplab_single_seed_development_v1/C/config.json').read_text())['engine']
 d={'status':'frozen_before_training_and_validation','created_utc':now(),'preflight_sha256':sha(CHECK/'preflight.json'),'reference_candidate':str(PREV.relative_to(ROOT)),'reference_candidate_sha256':sha(PREV),
    'code_hashes':{**prev['code_hashes'],**{n:sha(ROOT/n) for n in CODE}},'input_hashes':prev['input_hashes'],'initial_D':base['initial_D'],
    'm3_engine':engine,'data':'D237 labeled source; A484 image only; no A training labels or test/E4','teacher_view':'original normalized target image for M3 and M4; no teacher geometry',
    'student_view':'same exact synchronized horizontal/vertical flips and quarter turns; labels and loss-valid mask transformed to student view',
    'common':{'source_batch':8,'target_batch':8,'optimizer':'Adam fresh, lr 0.0001, no schedule','updates':400,'endpoint':'last student','bn':'student BN statistics frozen, teacher eval','precision':'student/teacher FP32, SAM local BF16, TF32 disabled after SAM construction','runtime':{'deterministic_algorithms':True,'cudnn_benchmark':False,'cudnn_deterministic':True,'tf32':False,'CUBLAS_WORKSPACE_CONFIG':':4096:8','cpu_threads':2,'workers':0},'ema_decay':0.99,'teacher_confidence':0.95,'pseudo_label_threshold':0.5,'loss':'source BCE+Dice + target BCE+Dice over kept pixels; weight=1'},
    'sampling':'source seed=seed, target sampler=100*seed+1, target geometry=100*seed+2, complete batches cross epoch; SAM calls preserve global RNG',
    'sam':{'checkpoint':str((ASSETS/sam['checkpoint']).resolve()),'sha256':sam['official_sha256_expected'],'code_commit':sam['official_code_commit'],'min_component_pixels':64,'component_probability_threshold':0.5,'confidence_threshold':0.95,'sam_default_output_probability_threshold':0.5,'sam_internal_detection_score_threshold':0.4,'tau_meaning':'candidate-mask IoU with teacher connected component; no effect on confidence or SAM internal thresholds','rules':'existing refinement, rejection, conflict, background and NoData rules unchanged'},
    'stage1':{'seed':17,'runs':['M3','M4_tau_0.4','M4_tau_0.5','M4_tau_0.6'],'candidate_taus':[0.4,0.5,0.6],'selection':'highest 400-step 71-tile validation IoU; exact ties prefer 0.5, then 0.4, then 0.6','no_intermediate_validation':True},
    'stage2':{'seeds':[42,123],'runs':['M3','M4_selected_tau'],'selected_tau_fixed_after_stage1':True},
    'evaluation':'final student only, 71 development validation tiles, threshold 0.5, valid-pixel pooled; no test/E4; same-region development repeat, not independent-region confirmation',
    'checkpoint_policy':'one complete state per run atomically replaced at 200 and 400; no SAM probability/mask cache','limits':'maximum 8 trainings; no budget/parameter extension',
    'space_preflight':test}
 with PROTO.open('x') as f:json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 with PROTO.with_suffix('.sha256').open('x') as f:f.write(sha(PROTO)+'  '+PROTO.name+'\n')
 OUT.mkdir(exist_ok=False);print('FROZEN',sha(PROTO),now(),flush=True)

def load_config():
 if sha(PROTO)!=PROTO.with_suffix('.sha256').read_text().split()[0]:raise ValueError('frozen protocol hash mismatch')
 c=json.loads(PROTO.read_text())
 if c['status']!='frozen_before_training_and_validation':raise ValueError('bad protocol')
 for n,h in {**c['code_hashes'],**c['input_hashes']}.items():
  if sha(ROOT/n)!=h:raise ValueError('frozen input/code changed '+n)
 return c

class AuditedRefiner:
 def __init__(self,refiner):self.refiner=refiner;self.pending=collections.Counter()
 def __call__(self,rgb,prob,valid):
  r=self.refiner(rgb,prob,valid);self.pending['images']+=1
  for k in ('teacher_components','boxes','candidate_masks','small_pixels','conflict_pixels','ignored_pixels'):self.pending[k]+=r.get(k,0)
  for x in r['records']:self.pending[x['status']]+=1
  return r
 def drain(self):d=dict(self.pending);self.pending.clear();return d

def gpu(b):return {k:v.cuda() if torch.is_tensor(v) and k not in ('raw_rgb','raw_valid','geometry','index') else v for k,v in b.items() if k!='matching'}

def execute(c,seed,method,tau,phase,counts):
 name=method if method=='M3' else 'M4_tau_'+str(tau);path=OUT/name/f'seed{seed}';path.mkdir(parents=True,exist_ok=True);identity=sha(PROTO)
 if (path/'summary.json').exists():
  prev=json.loads((path/'summary.json').read_text())
  if prev['status']!='completed' or prev['protocol_sha256']!=identity or sha(path/'last.pt')!=prev['checkpoint_sha256']:raise ValueError('completed output mismatch')
  print('REUSE_VERIFIED',name,seed,flush=True);return prev
 if (path/'validation_opened.json').exists():raise RuntimeError('Evaluation already opened: inspect manually; no repeat')
 if any(path.iterdir()) and not (path/'last.pt').exists():raise FileExistsError('unrecognized partial output')
 # Recheck the remaining complete states and an atomic replacement before each run.
 existing=len(list(OUT.glob('*/seed*/last.pt')));one=c['space_preflight']['per_checkpoint_bytes_estimate']
 free=os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize
 needed=(8-existing+1)*one+c['space_preflight']['safety_reserve_bytes']+c['space_preflight']['additional_allowance_bytes']
 if free<needed:raise RuntimeError(f'Insufficient space for remaining runs: free={free} required={needed}')
 print('SPACE_BEFORE_RUN',name,seed,'free',free,'required',needed,flush=True)
 before=dict(counts);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 source,target0=build_e3_data(PROFILE,BASIC_GEOMETRY,seed,mode='self_training');target=M4TargetDataset(PROFILE,BASIC_GEOMETRY,100*seed+2)
 student,_=build_deeplabv3plus('resnet50');init=c['initial_D'][str(seed)];initial=initialize_student_from_d(student,ROOT/init['path'],init['sha256'],'DeepLabV3Plus');student.cuda()
 config=dict(c['m3_engine']);ref=None;samload=None;predict=None
 if method=='M4':
  with _preserve_rng():predict,samload=predictor(json.loads(SAM.read_text()))
  reset_numeric();ref=AuditedRefiner(OnlineSAMRefiner(predict,tau=tau,min_area=64));config.update(m4_enabled=True,m4_tau=tau,m4_min_area=64)
 if not numeric_ok():raise RuntimeError('FP32 numerical settings changed')
 opt=torch.optim.Adam(student.parameters(),lr=0.0001)
 engine=M4EMAEngine(student,opt,config,ref) if method=='M4' else M3OriginalViewEngine(student,opt,config)
 if engine.successful_updates or opt.state:raise RuntimeError('optimizer must start fresh')
 bn=bn_snapshot(student);cursor,srng,trng=new_cursor(seed,source,target);cursor.update(target_trace=[],protocol_sha256=identity,method=method,seed=seed,tau=tau)
 cp=path/'last.pt'
 if cp.exists():
  cursor=engine.restore(cp)
  if (cursor['protocol_sha256'],cursor['method'],cursor['seed'],cursor['tau'])!=(identity,method,seed,tau):raise ValueError('resume identity mismatch')
  srng.bit_generator.state=cursor['source_rng'];trng.bit_generator.state=cursor['target_rng']
 t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
 while engine.successful_updates<400:
  sb,si=next_batch(source,'source',cursor,srng);tb,ti=next_batch(target,'target',cursor,trng)
  cursor['source_trace'].extend([[e,i,*map(int,sample_geometry(seed,e,i))] for e,i in si]);cursor['target_trace'].extend([[e,i,*map(int,sample_geometry(100*seed+2,e,i))] for e,i in ti])
  result=engine.step(gpu(sb),gpu(tb));stats=result['pseudo_label_diagnostics'];extra=ref.drain() if ref is not None else {}
  cursor['window'].append({'source_loss':result['source_loss'],'target_loss':result['target_loss'],'valid':stats['valid_pixels'],'positive':stats['retained_positive'],'negative':stats['retained_negative'],'total_pixels':8*512*512,'sam':extra})
  if not bn_ok(student,bn) or not numeric_ok() or any(p.dtype!=torch.float32 for p in student.parameters()):raise RuntimeError('BN/precision invariant failure')
  step=engine.successful_updates
  if result['optimizer_step_executed'] and step%50==0:
   w=cursor['window'];counter=collections.Counter()
   for z in w:counter.update(z['sam'])
   rec={'updates':step,'source_loss_mean':sum(z['source_loss'] for z in w)/len(w),'target_loss_mean':sum(z['target_loss'] for z in w)/len(w),'valid_pixels':sum(z['valid'] for z in w),'positive_pixels':sum(z['positive'] for z in w),'negative_pixels':sum(z['negative'] for z in w),'total_pixels':sum(z['total_pixels'] for z in w),'sam':dict(counter)}
   cursor['history'].append(rec);cursor['window']=[];print('UPDATE',name,seed,json.dumps(rec),flush=True)
  if result['optimizer_step_executed'] and step in (200,400):
   stat=os.statvfs(ROOT);free=stat.f_bavail*stat.f_frsize
   if free < 2*1024**3 + 512*1024**2:raise RuntimeError('Disk below safety reserve before checkpoint')
   cursor.update(source_rng=srng.bit_generator.state,target_rng=trng.bit_generator.state,elapsed_seconds=cursor['elapsed_seconds']+time.monotonic()-t0);t0=time.monotonic()
   engine.save(cp,extra=cursor);write(path/'status.json',{'status':'training','step':step,'checkpoint_sha256':sha(cp)});write(path/'history.json',cursor['history'])
 source_hash=hashlib.sha256(json.dumps(cursor['source_trace'],separators=(',',':')).encode()).hexdigest();target_hash=hashlib.sha256(json.dumps(cursor['target_trace'],separators=(',',':')).encode()).hexdigest()
 matched=json.loads((ROOT/f'experiments/e3_dacs_matched_controls_v1/ema/seed{seed}/summary.json').read_text())
 if source_hash!=matched['source_trace_sha256'] or target_hash!=matched['target_trace_sha256']:raise ValueError('sample/geometry trace differs')
 with (path/'validation_opened.json').open('x') as f:json.dump({'protocol_sha256':identity,'checkpoint_sha256':sha(cp),'seed':seed,'method':method,'tau':tau},f)
 phase['eval']=True;pre=json.loads((ROOT/PROFILE).read_text())['preprocessing'];val=FormalUAVDataset(SPLIT,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m','val',pre)
 if len(val)!=71:raise ValueError('unexpected validation count')
 evaluation=evaluate(student,DataLoader(val,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce');phase['eval']=False
 summary={'status':'completed','seed':seed,'method':method,'tau_iou':tau,'protocol_sha256':identity,'initial':initial,'updates':400,'evaluation':evaluation,'history':cursor['history'],'source_trace_sha256':source_hash,'target_trace_sha256':target_hash,
          'checkpoint_sha256':sha(cp),'training_elapsed_seconds':cursor['elapsed_seconds'],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'access':{k:counts[k]-before[k] for k in counts},'sam_strict_load':samload,'precision':'FP32, TF32 off; SAM local BF16'}
 write(path/'summary.json',summary);write(path/'status.json',{'status':'completed','step':400,'checkpoint_sha256':summary['checkpoint_sha256']});print('DONE',name,seed,json.dumps(evaluation['confusion']['metrics']),flush=True)
 del engine,opt,student,source,target,target0,ref,predict;gc.collect();torch.cuda.empty_cache();return summary

def select(c):
 path=OUT/'tau_selection.json';protocol=sha(PROTO)
 if path.exists():
  d=json.loads(path.read_text())
  if d['protocol_sha256']!=protocol:raise ValueError('selection protocol mismatch')
  return d['selected_tau']
 runs=[]
 for t in (0.4,0.5,0.6):
  p=OUT/f'M4_tau_{t}'/'seed17'/'summary.json';x=json.loads(p.read_text())
  if x['status']!='completed' or x['protocol_sha256']!=protocol:raise ValueError('stage1 not complete')
  runs.append({'tau':t,'iou':x['evaluation']['confusion']['metrics']['iou'],'summary_sha256':sha(p)})
 priority={0.5:0,0.4:1,0.6:2};chosen=sorted(runs,key=lambda x:(-x['iou'],priority[x['tau']]))[0]['tau']
 data={'status':'frozen','selected_tau':chosen,'rule':c['stage1']['selection'],'candidates':runs,'protocol_sha256':protocol,'selected_utc':now(),'limitation':'selected on seed17 and same-region development validation; seed42/123 are development repeats'}
 with path.open('x') as f:json.dump(data,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 print('TAU_SELECTED',chosen,json.dumps(data),flush=True);return chosen

def run():
 c=load_config();setup();reset_numeric();phase,counts,_,_,_,_=install_guard()
 execute(c,17,'M3',None,phase,counts)
 for tau in (0.4,0.5,0.6):execute(c,17,'M4',tau,phase,counts)
 tau=select(c)
 for seed in (42,123):execute(c,seed,'M3',None,phase,counts);execute(c,seed,'M4',tau,phase,counts)
 print('ALL_EIGHT_COMPLETED',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','freeze','run']);a=p.parse_args()
 try:{'preflight':preflight,'freeze':freeze,'run':run}[a.action]()
 except Exception:traceback.print_exc();raise
