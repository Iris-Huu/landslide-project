"""Continue the original LVD A_N seed17 head exactly from 400 to 800 updates."""
import csv, json, random, sys, time, traceback
from pathlib import Path
import numpy as np,rasterio,torch
from torch.utils.data import DataLoader,default_collate
from src.data.e2_training_v1 import E2TrainingDataset,ROOT
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY
from src.models.dinov3_segmentation import build_local_dinov3
from src.training.segmentation_steps import masked_dice_bce
from src.training.exploratory import evaluate
from scripts.training.run_dino_lvd_an237_development_400_v1 import sha,write,model_digest
OUT=ROOT/'experiments/dino_lvd_an237_seed17_continuation_800_v1';OLD=ROOT/'experiments/dino_lvd_an237_seed17_development_400_v1'
def main():
 cfg=json.loads((OLD/'config.json').read_text());pro=json.loads((OLD/'provenance.json').read_text());old=OLD/'checkpoint_400.pt';e=json.loads((OLD/'evaluation_400.json').read_text());c=torch.load(old,map_location='cpu',weights_only=False)
 if sha(old)!=e['checkpoint_sha256'] or c['config_sha256']!=sha(OLD/'config.json') or c['successful_updates']!=400:raise ValueError('Prior checkpoint/config mismatch')
 if not {'head','optimizer','rng','sampler','encoder_weights_sha256','encoder_state_sha256'}<=c.keys() or not {'python','numpy','torch','cuda','sampler'}<=c['rng'].keys() or not {'epoch','order','position'}<=c['sampler'].keys():raise ValueError('Missing complete recovery state')
 if len(c['optimizer']['param_groups'])!=1 or c['optimizer']['param_groups'][0]['lr']!=1e-4 or any(float(v['step'])!=400 for v in c['optimizer']['state'].values()):raise ValueError('Adam prior state mismatch')
 for p,h in pro['sources'].items():
  if sha(ROOT/p)!=h:raise ValueError('Original source hash mismatch '+p)
 weights=ROOT/cfg['encoder_weights'];reg=ROOT/cfg['data_registry'];split=ROOT/cfg['split']
 if sha(weights)!=pro['weights_sha256'] or sha(reg)!=pro['registry_sha256'] or sha(split)!=pro['split_sha256']:raise ValueError('Input hash mismatch')
 torch.set_num_threads(4);torch.manual_seed(17);torch.cuda.manual_seed_all(17);random.seed(17);np.random.seed(17)
 raw=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m';identity='RGB uint8 / 255';train=E2TrainingDataset(reg,'A',identity,BASIC_GEOMETRY,17);val=FormalUAVDataset(split,raw,'val',identity)
 if len(val)!=71 or train.manifest_sha256!=pro['manifest_sha256']:raise ValueError('manifest mismatch')
 trainpaths={str((ROOT/r[k]).resolve()) for r in train.rows for k in ('img_path','mask_path')}; valnames=[r['filename'] for r in csv.DictReader(split.open()) if r['split_v1']=='val'];valpaths={str((raw/k/n).resolve()) for n in valnames for k in ('img','mask')}
 phase={'evaluation':False};counts={'train_opens':0,'val_opens':0,'denied':0};original=rasterio.open
 def guarded(path,*args,**kwargs):
  s=str(Path(path).resolve())
  if s in trainpaths:counts['train_opens']+=1
  elif phase['evaluation'] and s in valpaths:counts['val_opens']+=1
  else:counts['denied']+=1;raise PermissionError('Blocked raster '+s)
  return original(path,*args,**kwargs)
 rasterio.open=guarded
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  path=Path(args[0]).resolve();s=str(path)
  if raw.resolve() in path.parents and s not in trainpaths and not(phase['evaluation'] and s in valpaths):counts['denied']+=1;raise PermissionError('Blocked A-domain path '+s)
 sys.addaudithook(audit)
 model=build_local_dinov3(weights.parent).cuda();before=model_digest(model)
 if before!=c['encoder_state_sha256'] or before!=pro['encoder_state_sha256_before'] or any(p.requires_grad for p in model.encoder.parameters()):raise ValueError('Encoder mismatch')
 model.head.load_state_dict(c['head'],strict=True);opt=torch.optim.Adam(model.head.parameters(),lr=1e-4);opt.load_state_dict(c['optimizer'])
 random.setstate(c['rng']['python']);np.random.set_state(c['rng']['numpy']);torch.set_rng_state(c['rng']['torch'].cpu());torch.cuda.set_rng_state_all([s.cpu() for s in c['rng']['cuda']]);rng=np.random.default_rng();rng.bit_generator.state=c['rng']['sampler'];epoch=c['sampler']['epoch'];order=c['sampler']['order'];pos=c['sampler']['position']
 if sorted(order)!=list(range(len(train))) or not 0<=pos<=len(order) or epoch<1:raise ValueError('Invalid sampler cursor')
 write(OUT/'resume_audit.json',{'status':'verified','checkpoint_sha256':sha(old),'original_config_sha256':sha(OLD/'config.json'),'encoder_state_sha256':before,'optimizer_steps':400,'epoch':epoch,'position':pos,'global_rng':['python','numpy','torch','cuda'],'sampler_rng':True,'scheduler':'none','scaler':'none','runner_sha256':sha(Path(__file__))})
 history=[];started=time.monotonic();torch.cuda.reset_peak_memory_stats()
 for step in range(401,801):
  samples=[]
  for _ in range(4):
   if pos==len(order):epoch+=1;order=rng.permutation(len(train)).tolist();pos=0
   idx=order[pos];pos+=1;train.set_epoch(epoch);samples.append(train[idx])
  x,y,v=default_collate(samples);x,y,v=x.cuda(),y.cuda(),v.cuda();model.train();opt.zero_grad(set_to_none=True);loss=masked_dice_bce(model(x),y,v);loss.backward();grad_sq=0.
  for p in model.head.parameters():
   if p.grad is None or not torch.isfinite(p.grad).all():raise RuntimeError('invalid head gradient')
   grad_sq+=float(p.grad.detach().square().sum())
  if any(p.grad is not None for p in model.encoder.parameters()) or model.encoder.training:raise RuntimeError('encoder invariant')
  opt.step();row={'step':step,'loss':float(loss.detach()),'valid_pixels':int(v.sum()),'head_gradient_l2':grad_sq**.5,'elapsed_seconds':time.monotonic()-started};history.append(row)
  if step%25==0:print('UPDATE',json.dumps(row),flush=True);write(OUT/'history.json',history);write(OUT/'status.json',{'status':'running','step':step})
  if step in (600,800):
   cp={'head':model.head.state_dict(),'optimizer':opt.state_dict(),'successful_updates':step,'encoder_weights_sha256':cfg['encoder_weights_sha256'],'encoder_state_sha256':before,'config_sha256':sha(OLD/'config.json'),'continuation_config_sha256':sha(OUT/'config.json'),'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'sampler':rng.bit_generator.state},'sampler':{'epoch':epoch,'order':order,'position':pos}}
   path=OUT/f'checkpoint_{step}.pt';tmp=path.with_suffix('.tmp');torch.save(cp,tmp);tmp.replace(path)
 phase['evaluation']=True;ev=evaluate(model,DataLoader(val,batch_size=4,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce');phase['evaluation']=False
 after=model_digest(model)
 if before!=after:raise RuntimeError('Encoder changed')
 out={'status':'completed','successful_updates':800,'validation':ev,'checkpoint_sha256':sha(OUT/'checkpoint_800.pt'),'encoder_unchanged':True,'elapsed_seconds':time.monotonic()-started,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'access':counts};write(OUT/'summary.json',out);write(OUT/'status.json',{'status':'completed','step':800});print('COMPLETED',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:write(OUT/'failure.json',{'exception':repr(e),'traceback':traceback.format_exc()});raise
