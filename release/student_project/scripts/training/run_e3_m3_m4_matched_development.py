"""Candidate E3 M3/M4 development runner. No work occurs without --execute."""
import argparse, csv, hashlib, json, os, random, subprocess, sys
from importlib.metadata import version
from pathlib import Path
import numpy as np
import rasterio, torch
from torch.utils.data import DataLoader, default_collate
from src.data.e3_training_v1 import ROOT, E3UnlabeledTargetDataset
from src.data.e3_m4_target import M4TargetDataset
from src.data.e2_training_v1 import E2TrainingDataset
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY, sample_geometry
from src.data_audit.e2_common import sha
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import SelfTrainingEngine, build_e3_data, initialize_student_from_d, _preserve_rng
from src.training.e3_m4_online import M4EMAEngine, OnlineSAMRefiner, release_sam_global_autocast
from src.training.e3_sam31_checkpoint import complete_rope_state
from src.training.e3_sam31_session import fix_session_init_compatibility
from src.training.exploratory import evaluate
from scripts.training.run_e3_deeplab_development import PROFILE, SPLIT, SPLIT_SHA, bn_snapshot, bn_ok, write

CONFIG = ROOT/'configs/protocols/current/e3_m3_m4_matched_candidate_v1.json'
ASSETS = Path('/root/autodl-tmp/sam3_m4_assets')
OUT = ROOT/'experiments/e3_m3_m4_matched_candidate_v1'

def check(seed, method):
 c=json.loads(CONFIG.read_text()); baseline=json.loads((ROOT/c['baseline']).read_text()); sam=json.loads((ROOT/c['sam_config']).read_text())
 if seed not in c['seeds'] or method not in ('M3','M4'): raise ValueError('unsupported seed or method')
 if (baseline['updates'],baseline['batch_source'],baseline['batch_target'],baseline['FP32'],baseline['Adam_lr'],baseline['ema'],baseline['confidence'],baseline['target_weight'],baseline['warmup'])!=(200,8,8,True,0.0001,0.99,0.95,1,0): raise ValueError('Baseline settings mismatch')
 for name,expected in c['input_hashes'].items():
  if sha(ROOT/name)!=expected: raise ValueError('Input hash mismatch: '+name)
 for name,expected in c['code_hashes'].items():
  if sha(ROOT/name)!=expected: raise ValueError('Code hash mismatch: '+name)
 initial=baseline['initial_D'][str(seed)]
 if sha(ROOT/initial['path'])!=initial['sha256']: raise ValueError('D checkpoint hash mismatch')
 if method=='M4':
  w=ASSETS/sam['checkpoint']
  if w.stat().st_size!=sam['checkpoint_size_bytes'] or sha(w)!=sam['official_sha256_expected']: raise ValueError('SAM checkpoint mismatch')
  if subprocess.check_output(['git','-C',str(ASSETS/'sam3'),'rev-parse','HEAD'],text=True).strip()!=sam['official_code_commit']: raise ValueError('SAM revision mismatch')
 if sha(SPLIT)!=SPLIT_SHA: raise ValueError('Frozen split mismatch')
 return c, baseline, sam, initial

def predictor(sam):
 from sam3.model_builder import build_sam3_multiplex_video_predictor
 if torch.is_autocast_enabled('cuda'): raise RuntimeError('Unexpected autocast before SAM construction')
 loads=[]; original=torch.nn.Module.load_state_dict
 def guarded(module,state,*args,**kwargs):
  if module.__class__.__name__!='Sam3MultiplexTrackingWithInteractivity': return original(module,state,*args,**kwargs)
  completed,derived=complete_rope_state(module,state); result=original(module,completed,strict=True); actual=module.state_dict()
  if result.missing_keys or result.unexpected_keys or any(not torch.equal(actual[k].detach().cpu(),v.detach().cpu()) for k,v in completed.items()): raise ValueError('SAM strict value verification failed')
  loads.append({'original':len(state),'derived':len(derived),'verified':len(completed)})
  return result
 torch.nn.Module.load_state_dict=guarded
 try: p=build_sam3_multiplex_video_predictor(checkpoint_path=str(ASSETS/sam['checkpoint']),compile=False,use_fa3=False)
 finally: torch.nn.Module.load_state_dict=original
 if len(loads)!=1: raise RuntimeError('SAM strict load audit missing')
 release_sam_global_autocast(p); fix_session_init_compatibility(p)
 return p,loads[0]

def execute(c,baseline,sam,initial,seed,method):
 if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8': raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch')
 if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
 torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_num_threads(4)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 source,target0=build_e3_data(PROFILE,BASIC_GEOMETRY,seed,mode='self_training');target0.seed=100*seed+2
 target=M4TargetDataset(PROFILE,BASIC_GEOMETRY,100*seed+2) if method=='M4' else target0
 allowed_target={str(p) for p,_ in target0._allowed.values()}; allowed_source={str((ROOT/r[k]).resolve()) for r in source.base.data.rows for k in ('img_path','mask_path')}
 raw=(ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m').resolve();names=[r['filename'] for r in csv.DictReader(SPLIT.open()) if r['split_v1']=='val']
 if len(names)!=71: raise ValueError('Validation split mismatch')
 allowed_val={str((raw/k/n).resolve()) for n in names for k in ('img','mask')}; phase={'eval':False};original_open=rasterio.open
 def guarded(path,*args,**kwargs):
  p=str(Path(path).resolve())
  if p not in allowed_source|allowed_target|(allowed_val if phase['eval'] else set()): raise PermissionError('Blocked raster access '+p)
  return original_open(path,*args,**kwargs)
 rasterio.open=guarded
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)): return
  p=Path(args[0]).resolve()
  if raw in p.parents and str(p) not in allowed_target and not(phase['eval'] and str(p) in allowed_val): raise PermissionError('Blocked A domain access '+str(p))
 sys.addaudithook(audit)
 try: rasterio.open(raw/'mask'/target0.rows[0]['filename'])
 except PermissionError: pass
 else: raise RuntimeError('Target mask protection failed')
 student,_=build_deeplabv3plus('resnet50');initialize_student_from_d(student,ROOT/initial['path'],initial['sha256'],'DeepLabV3Plus');student.cuda()
 config=json.loads((ROOT/'experiments/e3_deeplab_single_seed_development_v1/C/config.json').read_text())['engine'];refiner=None;load=None
 if method=='M4':
  with _preserve_rng(): p,load=predictor(sam)
  refiner=OnlineSAMRefiner(p,tau=c['m4']['tau_candidate'],min_area=c['m4']['min_component_pixels']);config=dict(config,m4_enabled=True,m4_tau=c['m4']['tau_candidate'],m4_min_area=c['m4']['min_component_pixels'])
 opt=torch.optim.Adam(student.parameters(),lr=baseline['Adam_lr']);engine=M4EMAEngine(student,opt,config,refiner) if method=='M4' else SelfTrainingEngine(student,opt,config)
 if torch.is_autocast_enabled('cuda'): raise RuntimeError('Unexpected autocast for student')
 bn=bn_snapshot(student);srng=np.random.default_rng(seed);trng=np.random.default_rng(100*seed+1)
 cursor={'source_epoch':1,'target_epoch':1,'source_pos':0,'target_pos':0,'source_order':srng.permutation(len(source)).tolist(),'target_order':trng.permutation(len(target)).tolist(),'source_trace':[],'history':[],'window':[],'protocol_sha256':sha(CONFIG),'method':method,'seed':seed}
 path=OUT/method/f'seed{seed}';path.mkdir(parents=True,exist_ok=True);cp=path/'last.pt'
 if cp.exists():
  cursor=engine.restore(cp)
  if (cursor['protocol_sha256'],cursor['method'],cursor['seed'])!=(sha(CONFIG),method,seed): raise ValueError('Resume identity mismatch')
  srng.bit_generator.state=cursor['source_rng'];trng.bit_generator.state=cursor['target_rng']
 def batch(ds,prefix,rng):
  items=[];indices=[]
  for _ in range(8):
   if cursor[prefix+'_pos']==len(cursor[prefix+'_order']):cursor[prefix+'_epoch']+=1;cursor[prefix+'_pos']=0;cursor[prefix+'_order']=rng.permutation(len(ds)).tolist()
   e=cursor[prefix+'_epoch'];i=cursor[prefix+'_order'][cursor[prefix+'_pos']];cursor[prefix+'_pos']+=1;ds.set_epoch(e);items.append(ds[i]);indices.append((e,i))
  return default_collate(items),indices
 def gpu(b):return {k:v.cuda() if torch.is_tensor(v) and k not in ('raw_rgb','raw_valid','geometry','index') else v for k,v in b.items() if k!='matching'}
 write(path/'runtime.json',{'config_sha256':sha(CONFIG),'seed':seed,'method':method,'initial':initial,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'code_hashes':c['code_hashes'],'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'numpy':np.__version__,'scipy':version('scipy'),'rasterio':rasterio.__version__,'pillow':version('pillow'),'timm':version('timm'),'sam_checkpoint_sha256':sam['official_sha256_expected'] if method=='M4' else None,'device':torch.cuda.get_device_name(0),'sam_code':sam['official_code_commit'] if method=='M4' else None,'sam_strict_load':load,'precision':'FP32 student and teacher; SAM prompt local BF16','deterministic':True,'cublas_workspace_config':os.environ['CUBLAS_WORKSPACE_CONFIG']})
 while engine.successful_updates<baseline['updates']:
  sb,indices=batch(source,'source',srng);tb,_=batch(target,'target',trng);cursor['source_trace'].extend([[e,i,*map(int,sample_geometry(seed,e,i))] for e,i in indices]);r=engine.step(gpu(sb),gpu(tb));cursor['window'].append(r)
  if not bn_ok(student,bn) or torch.is_autocast_enabled('cuda'):raise RuntimeError('BN or autocast invariant failed')
  step=engine.successful_updates
  if step%50==0:
   cursor['history'].append({'step':step,'updates':cursor['window']});cursor['window']=[];cursor.update(source_rng=srng.bit_generator.state,target_rng=trng.bit_generator.state);engine.save(cp,extra=cursor);write(path/'history.json',cursor['history']);print('UPDATE',method,seed,step,flush=True)
 trace=hashlib.sha256(json.dumps(cursor['source_trace'],separators=(',',':')).encode()).hexdigest()
 phase['eval']=True;pre=json.loads((ROOT/PROFILE).read_text())['preprocessing'];val=FormalUAVDataset(SPLIT,raw,'val',pre);src=E2TrainingDataset(ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json','D',pre,None,17)
 def ev(ds):return evaluate(student,DataLoader(ds,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce')
 write(path/'evaluation.json',{'endpoint':'final student','validation':ev(val),'source_original':ev(src),'source_trace_sha256':trace,'checkpoint_sha256':sha(cp),'samples':{'source':len(src),'validation':len(val)}});print('COMPLETED',method,seed,flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--method',choices=['M3','M4'],required=True);ap.add_argument('--seed',type=int,choices=[17,42,123],required=True);ap.add_argument('--execute',action='store_true');args=ap.parse_args()
 cfg,base,sam,init=check(args.seed,args.method);print('PREFLIGHT_OK',args.method,args.seed,init['sha256'],flush=True)
 if args.execute:execute(cfg,base,sam,init,args.seed,args.method)
