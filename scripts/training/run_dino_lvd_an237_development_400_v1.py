"""One fixed DINO LVD A_N seed17 development run; no formal test."""
import csv, hashlib, json, os, random, sys, time, traceback
from pathlib import Path
import numpy as np
import rasterio, torch
from torch.utils.data import DataLoader, default_collate
from src.data.e2_training_v1 import E2TrainingDataset, ROOT
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY
from src.models.dinov3_segmentation import build_local_dinov3
from src.training.segmentation_steps import masked_dice_bce
from src.training.exploratory import evaluate

OUT=ROOT/'experiments/dino_lvd_an237_seed17_development_400_v1'; CFG=OUT/'config.json'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def write(path, obj):
 p=Path(path); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); tmp.replace(p)
def model_digest(model):
 h=hashlib.sha256()
 for n,t in model.encoder.state_dict().items():
  h.update(n.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def main():
 cfg=json.loads(CFG.read_text());weights=ROOT/cfg['encoder_weights']
 if sha(weights)!=cfg['encoder_weights_sha256']:raise ValueError('Pretrained weight hash mismatch')
 torch.set_num_threads(4);torch.manual_seed(17);torch.cuda.manual_seed_all(17);random.seed(17);np.random.seed(17)
 raw=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m';split=ROOT/cfg['split'];reg=ROOT/cfg['data_registry']
 identity='RGB uint8 / 255'
 train=E2TrainingDataset(reg,'A',identity,BASIC_GEOMETRY,17)
 train_eval=E2TrainingDataset(reg,'A',identity,None,17)
 val=FormalUAVDataset(split,raw,'val',identity)
 if len(val)!=71:raise ValueError('Unexpected validation count')
 trainpaths={str((ROOT/r[k]).resolve()) for r in train.rows for k in ('img_path','mask_path')}
 valnames=[r['filename'] for r in csv.DictReader(split.open()) if r['split_v1']=='val']
 valpaths={str((raw/k/n).resolve()) for n in valnames for k in ('img','mask')}
 phase={'evaluation':False};counts={'train_opens':0,'val_opens':0,'denied':0}
 original=rasterio.open
 def guarded(path,*args,**kwargs):
  s=str(Path(path).resolve())
  if s in trainpaths: counts['train_opens']+=1
  elif phase['evaluation'] and s in valpaths: counts['val_opens']+=1
  else: counts['denied']+=1;raise PermissionError('Blocked raster '+s)
  return original(path,*args,**kwargs)
 rasterio.open=guarded
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  path=Path(args[0]).resolve();s=str(path)
  if raw.resolve() in path.parents and s not in trainpaths and not(phase['evaluation'] and s in valpaths):
   counts['denied']+=1;raise PermissionError('Blocked A-domain path '+s)
 sys.addaudithook(audit)
 snapshot=weights.parent
 model=build_local_dinov3(snapshot).cuda();model.train()
 if any(p.requires_grad for p in model.encoder.parameters()) or model.encoder.training:raise RuntimeError('encoder not frozen/eval')
 encoder_before=model_digest(model);opt=torch.optim.Adam(model.head.parameters(),lr=1e-4)
 source_files=['scripts/training/run_dino_lvd_an237_development_400_v1.py','src/models/dinov3_segmentation.py','src/data/e2_training_v1.py','src/data/uav_formal_v1.py','src/training/segmentation_steps.py','src/training/exploratory.py']
 provenance={'config_sha256':sha(CFG),'weights_sha256':sha(weights),'encoder_state_sha256_before':encoder_before,'manifest_sha256':train.manifest_sha256,'registry_sha256':sha(reg),'split_sha256':sha(split),'sources':{p:sha(ROOT/p) for p in source_files},'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'no_formal_test':True,'identity_dataset_normalization':'encoder normalizes exactly once'}
 write(OUT/'provenance.json',provenance)
 rng=np.random.default_rng(17);order=rng.permutation(len(train)).tolist();pos=0;epoch=1; history=[];started=time.monotonic();torch.cuda.reset_peak_memory_stats()
 for step in range(1,401):
  samples=[]
  for _ in range(4):
   if pos==len(order):epoch+=1;order=rng.permutation(len(train)).tolist();pos=0
   idx=order[pos];pos+=1;train.set_epoch(epoch);samples.append(train[idx])
  x,y,v=default_collate(samples);x,y,v=x.cuda(),y.cuda(),v.cuda();model.train();opt.zero_grad(set_to_none=True)
  loss=masked_dice_bce(model(x),y,v);loss.backward();grad_sq=0.
  for p in model.head.parameters():
   if p.grad is None or not torch.isfinite(p.grad).all():raise RuntimeError('nonfinite or missing head gradient')
   grad_sq+=float(p.grad.detach().square().sum())
  if any(p.grad is not None for p in model.encoder.parameters()):raise RuntimeError('encoder gradient detected')
  opt.step();row={'step':step,'loss':float(loss.detach()),'valid_pixels':int(v.sum()),'head_gradient_l2':grad_sq**.5,'elapsed_seconds':time.monotonic()-started}
  history.append(row)
  if step%25==0:print('UPDATE',json.dumps(row),flush=True);write(OUT/'history.json',history)
  if step in (200,400):
   checkpoint={'head':model.head.state_dict(),'optimizer':opt.state_dict(),'successful_updates':step,'encoder_weights_sha256':cfg['encoder_weights_sha256'],'encoder_state_sha256':encoder_before,'config_sha256':sha(CFG),'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'sampler':rng.bit_generator.state},'sampler':{'epoch':epoch,'order':order,'position':pos}}
   path=OUT/f'checkpoint_{step}.pt';tmp=path.with_suffix('.tmp');torch.save(checkpoint,tmp);tmp.replace(path)
   phase['evaluation']=True
   def ev(ds):return evaluate(model,DataLoader(ds,batch_size=4,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce')
   result={'validation':ev(val),'train':ev(train_eval),'checkpoint_sha256':sha(path),'successful_updates':step,'endpoint':'student head','elapsed_seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'access':counts.copy()}
   phase['evaluation']=False;write(OUT/f'evaluation_{step}.json',result);print('EVALUATED',step,json.dumps({'validation_iou':result['validation']['confusion']['metrics']['iou'],'train_iou':result['train']['confusion']['metrics']['iou']}),flush=True)
  write(OUT/'status.json',{'status':'running','step':step}) if step%25==0 else None
 encoder_after=model_digest(model)
 if encoder_before!=encoder_after:raise RuntimeError('Frozen encoder state changed')
 write(OUT/'summary.json',{'status':'completed','encoder_unchanged':True,'encoder_state_sha256_before':encoder_before,'encoder_state_sha256_after':encoder_after,'elapsed_seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'access':counts,'evaluations':[json.loads((OUT/f'evaluation_{s}.json').read_text()) for s in (200,400)]})
 write(OUT/'status.json',{'status':'completed','step':400});print('COMPLETED',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  write(OUT/'failure.json',{'exception':repr(e),'traceback':traceback.format_exc()});raise
