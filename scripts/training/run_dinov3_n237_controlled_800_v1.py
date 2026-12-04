"""One fixed DINOv3 N237 controlled run, training only plus A dev validation."""
import argparse,csv,hashlib,json,random,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np,rasterio,torch
from torch.utils.data import DataLoader,default_collate
from src.data.e2_training_v1 import E2TrainingDataset,ROOT
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY,sample_geometry
from src.models.dinov3_segmentation import build_local_dinov3
from src.training.segmentation_steps import masked_dice_bce
from src.training.exploratory import evaluate
from scripts.training.run_dino_lvd_an237_development_400_v1 import sha,write,model_digest
CFG=ROOT/'configs/protocols/current/dinov3_n237_controlled_800_v1.json';EXP=ROOT/'experiments/dinov3_n237_controlled_800_v1'
def tensor_hash(state):
 h=hashlib.sha256()
 for n,t in state.items():
  a=t.detach().cpu().contiguous();h.update(n.encode());h.update(str(a.dtype).encode());h.update(str(tuple(a.shape)).encode());h.update(a.numpy().tobytes())
 return h.hexdigest()
def main(v,u,seed):
 config=json.loads(CFG.read_text());sc=config['variants'][v];path=EXP/v/u/f'seed{seed}';path.mkdir(parents=True,exist_ok=True)
 if (path/'summary.json').exists():
  s=json.loads((path/'summary.json').read_text())
  if s['status']=='completed' and s['config_sha256']==sha(CFG) and sha(path/'last.pt')==s['checkpoint_sha256']:print('REUSE',v,u,seed,flush=True);return
  raise ValueError('Existing summary fails integrity check')
 if v not in config['variants'] or u not in config['units'] or seed not in config['seeds']:raise ValueError('Unregistered matrix cell')
 snapshot=ROOT/sc['snapshot'];weights=snapshot/'model.safetensors';reg=ROOT/config['registry'];split=ROOT/config['split']
 for p,expected in [(weights,sc['weights_sha256']),(snapshot/'config.json',sc['config_sha256']),(snapshot/'preprocessor_config.json',sc['preprocessor_sha256']),(reg,config['registry_sha256']),(split,config['split_sha256'])]:
  if sha(p)!=expected:raise ValueError('Input hash mismatch: '+str(p))
 original=json.loads((ROOT/'experiments/dinov3_n237_controlled_800_v1/source_snapshot/manifest.json').read_text())
 for p,h in original['files'].items():
  if sha(ROOT/p)!=h:raise ValueError('Source changed since freeze '+p)
 torch.set_num_threads(4);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);np.random.seed(seed)
 train=E2TrainingDataset(reg,u,'RGB uint8 / 255',BASIC_GEOMETRY,seed)
 if train.manifest_sha256!=config['unit_manifests'][u]['sha256']:raise ValueError('Manifest mismatch')
 raw=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m'; sourcepaths={str((ROOT/r[k]).resolve()) for r in train.rows for k in ('img_path','mask_path')}
 valpaths=set();phase={'val':False};counts={'source_open':0,'validation_open':0,'denied':0}
 if u=='A':
  valnames=[r['filename'] for r in csv.DictReader(split.open()) if r['split_v1']=='val'];valpaths={str((raw/k/n).resolve()) for n in valnames for k in ('img','mask')}
  if len(valnames)!=71:raise ValueError('Validation count mismatch')
  val=FormalUAVDataset(split,raw,'val','RGB uint8 / 255')
 realopen=rasterio.open
 def guarded(p,*args,**kwargs):
  s=str(Path(p).resolve())
  if s in sourcepaths:counts['source_open']+=1
  elif phase['val'] and s in valpaths:counts['validation_open']+=1
  else:counts['denied']+=1;raise PermissionError('Blocked raster '+s)
  return realopen(p,*args,**kwargs)
 rasterio.open=guarded
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  p=Path(args[0]).resolve();s=str(p)
  if (ROOT/'data/raw').resolve() in p.parents and s not in sourcepaths and not(phase['val'] and s in valpaths):counts['denied']+=1;raise PermissionError('Blocked raw path '+s)
 sys.addaudithook(audit)
 model=build_local_dinov3(snapshot).cuda();model.train()
 if model.encoder.training or any(p.requires_grad for p in model.encoder.parameters()):raise RuntimeError('Frozen encoder invariant failed')
 if model.encoder.config.hidden_size!=1024 or model.encoder.config.patch_size!=16 or model.encoder.config.num_register_tokens!=4 or model.head.in_channels!=1024:raise ValueError('Incompatible encoder geometry')
 if model.mean.flatten().tolist()!=torch.tensor(sc['mean'],dtype=torch.float32).tolist() or model.std.flatten().tolist()!=torch.tensor(sc['std'],dtype=torch.float32).tolist():raise ValueError('Model normalization does not match local pretrained config')
 enc_before=model_digest(model);head_initial=tensor_hash(model.head.state_dict());optimizer=torch.optim.Adam(model.head.parameters(),lr=1e-4);rng=np.random.default_rng(seed);order=rng.permutation(len(train)).tolist();pos=0;epoch=1;step=0;history=[];trace=[]
 identity={'config_sha256':sha(CFG),'variant':v,'unit':u,'seed':seed,'manifest_sha256':train.manifest_sha256,'registry_sha256':sha(reg),'encoder_weights_sha256':sha(weights),'encoder_state_sha256_before':enc_before,'head_initial_sha256':head_initial,'source_snapshot_sha256':sha(EXP/'source_snapshot/manifest.json'),'environment':{'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'numpy':np.__version__,'gpu':torch.cuda.get_device_name(0)},'git_head':subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,text=True,capture_output=True,check=True).stdout.strip(),'official_normalization':{'mean':sc['mean'],'std':sc['std']},'prior_protocol_development':False}
 identity_path=path/'identity.json'
 if identity_path.exists():
  old=json.loads(identity_path.read_text())
  if old!=identity:raise ValueError('Resume identity differs')
 else:write(identity_path,identity)
 cp=path/'last.pt'
 if cp.exists():
  s=torch.load(cp,map_location='cpu',weights_only=False)
  if s['identity_sha256']!=sha(identity_path) or s['encoder_state_sha256']!=enc_before or s['successful_updates']>800:raise ValueError('Resume checkpoint mismatch')
  model.head.load_state_dict(s['head']);optimizer.load_state_dict(s['optimizer']);step=s['successful_updates'];epoch=s['sampler']['epoch'];pos=s['sampler']['position'];order=s['sampler']['order'];history=s['history'];trace=s['source_trace'];rng.bit_generator.state=s['rng']['sampler'];random.setstate(s['rng']['python']);np.random.set_state(s['rng']['numpy']);torch.set_rng_state(s['rng']['torch'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in s['rng']['cuda']]);print('RESUME',v,u,seed,step,flush=True)
 if len(trace)!=step*4 or len(history)!=step:raise ValueError('Recovery trace length mismatch')
 started=time.monotonic();torch.cuda.reset_peak_memory_stats();first=[]
 while step<800:
  samples=[]
  for _ in range(4):
   if pos==len(order):epoch+=1;pos=0;order=rng.permutation(len(train)).tolist()
   idx=order[pos];pos+=1;train.set_epoch(epoch);samples.append(train[idx]);trace.append([epoch,idx,*map(int,sample_geometry(seed,epoch,idx))])
  x,y,valid=default_collate(samples);x,y,valid=x.cuda(),y.cuda(),valid.cuda();model.train();optimizer.zero_grad(set_to_none=True);logits=model(x);loss=masked_dice_bce(logits,y,valid)
  if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
  loss.backward();grads=[p.grad for p in model.head.parameters()]
  if len(grads)!=2 or any(g is None or not torch.isfinite(g).all() for g in grads):raise RuntimeError('Missing/nonfinite head gradient')
  grad_norm=sum(float(g.detach().square().sum()) for g in grads)**.5
  if grad_norm<=0 or model.encoder.training or any(p.requires_grad or p.grad is not None for p in model.encoder.parameters()):raise RuntimeError('Gradient or encoder invariant failed')
  optimizer.step();step+=1;record={'step':step,'loss':float(loss.detach()),'valid_pixels':int(valid.sum()),'head_gradient_l2':grad_norm};history.append(record)
  if step<=3:first.append({'step':step,'input_shape':list(x.shape),'logits_shape':list(logits.shape),'label_shape':list(y.shape),'encoder_eval':not model.encoder.training,'encoder_gradient_absent':True,'head_gradient_l2':grad_norm,'finite_logits':bool(torch.isfinite(logits).all())})
  if step%50==0:print('UPDATE',v,u,seed,step,'loss',round(sum(t['loss'] for t in history[-50:])/50,5),flush=True);write(path/'history.json',history)
  if step%100==0:
   state={'head':model.head.state_dict(),'optimizer':optimizer.state_dict(),'successful_updates':step,'identity_sha256':sha(identity_path),'encoder_state_sha256':enc_before,'head_initial_sha256':head_initial,'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'sampler':rng.bit_generator.state},'sampler':{'epoch':epoch,'position':pos,'order':order},'history':history,'source_trace':trace}
   tmp=path/'last.pt.tmp';torch.save(state,tmp);tmp.replace(cp);write(path/'status.json',{'status':'training','step':step,'checkpoint_sha256':sha(cp)})
 enc_after=model_digest(model)
 if enc_after!=enc_before:raise RuntimeError('Encoder state changed')
 if any(float(z['step'])!=800 for z in optimizer.state.values()):raise RuntimeError('Adam step mismatch')
 result={'status':'completed','config_sha256':sha(CFG),'identity_sha256':sha(identity_path),'variant':v,'unit':u,'seed':seed,'successful_updates':step,'checkpoint_sha256':sha(cp),'encoder_unchanged':True,'encoder_state_sha256_after':enc_after,'head_initial_sha256':head_initial,'head_final_sha256':tensor_hash(model.head.state_dict()),'source_trace_sha256':hashlib.sha256(json.dumps(trace,separators=(',',':')).encode()).hexdigest(),'first_three_updates':first,'training_loss_mean_last_100':sum(x['loss'] for x in history[-100:])/100,'training_valid_pixels':sum(x['valid_pixels'] for x in history),'access':counts,'elapsed_seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'development_validation':None,'formal_test_access':False}
 if result['head_initial_sha256']==result['head_final_sha256']:raise RuntimeError('Head unchanged')
 if u=='A':
  phase['val']=True;result['development_validation']=evaluate(model,DataLoader(val,batch_size=4,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce');phase['val']=False;result['access']=counts.copy();result['elapsed_seconds']=time.monotonic()-started;result['peak_allocated_bytes']=torch.cuda.max_memory_allocated();result['peak_reserved_bytes']=torch.cuda.max_memory_reserved()
 write(path/'summary.json',result);write(path/'status.json',{'status':'completed','step':800,'checkpoint_sha256':result['checkpoint_sha256']});print('COMPLETED',v,u,seed,'seconds',round(result['elapsed_seconds'],1),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--variant',required=True);a.add_argument('--unit',required=True);a.add_argument('--seed',required=True,type=int);args=a.parse_args();path=EXP/args.variant/args.unit/f'seed{args.seed}';path.mkdir(parents=True,exist_ok=True)
 try:main(args.variant,args.unit,args.seed)
 except Exception as e:write(path/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
