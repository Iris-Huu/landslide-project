"""Precommitted paired-resolution development; accesses only two frozen CAS train/val manifests."""
import csv, hashlib, json, random, time, traceback
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, default_collate
from src.data.e2_training_v1 import ROOT
from src.data.geometric_augmentation import apply_geometry, sample_geometry
from src.data.preprocessing import preprocess_rgb_uint8
from src.metrics.checkpoint_evaluation import read_tile
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.exploratory import evaluate
from src.training.fixed_updates import next_batch_indices, model_state_sha256
from src.training.segmentation_steps import masked_dice_bce
from scripts.training.run_resolution_endpoints_exploration_v1 import CacheDataset

CONFIG = ROOT/'configs/protocols/current/resolution_paired_development_v1.json'
OLD = ROOT/'experiments/resolution_endpoints_exploration_v1'
DATA = ROOT/'data/interim/degradation/endpoints_exploration_v1'
OUT = ROOT/'experiments/resolution_paired_development_v1'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists(): raise FileExistsError(p)
 with p.open('x') as f: json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
class OriginalValidation(Dataset):
 def __init__(self, rows, audit, pre, source):
  self.rows=rows;self.audit={r['filename']:r for r in audit};self.pre=pre;self.source=source
 def __len__(self): return len(self.rows)
 def __getitem__(self,i):
  row=self.rows[i]
  if row['split']!='val' or row['img_path']!=f"data/raw/CAS/{self.source}/img/{row['filename']}" or row['mask_path']!=f"data/raw/CAS/{self.source}/mask/{row['filename']}": raise ValueError('input outside frozen source/validation manifest')
  for key,hashkey in [('img_path','img_sha256'),('mask_path','mask_sha256')]:
   if sha(ROOT/row[key])!=row[hashkey]: raise ValueError('original validation hash mismatch')
  x,y,v=read_tile(row,ROOT,512)
  with np.load(ROOT/self.audit[row['filename']]['cache_path'],allow_pickle=False) as z:
   if not np.array_equal(y,z['label']) or not np.array_equal(v,z['valid']): raise ValueError('original/cache label or valid mismatch')
  x=x.copy();x[:,~v]=0
  return torch.from_numpy(preprocess_rgb_uint8(x,self.pre).copy()),torch.from_numpy(y.copy()).unsqueeze(0).float(),torch.from_numpy(v.copy()).unsqueeze(0)
def main():
 c=json.loads(CONFIG.read_text()); tstart=time.monotonic();OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'summary.json').exists() or (OUT/'run_started.json').exists(): raise FileExistsError('Refuse to overwrite existing run')
 expected={'scripts/training/run_resolution_endpoints_exploration_v1.py':'old_runner','src/data/degradation.py':'transform','src/models/deeplabv3plus.py':'model'}
 provenance=json.loads((OLD/'run_provenance.json').read_text())
 for f,k in expected.items():
  if sha(ROOT/f)!=provenance[{'old_runner':'runner_sha256','transform':'dataset_transform_sha256','model':'model_sha256'}[k]]: raise ValueError('old provenance mismatch '+f)
 if sha(OLD/'config.json')!=c['old_config_sha256'] or sha(DATA/'split_audit.json')!=c['split_audit_sha256'] or sha(DATA/'cache_audit.json')!=c['cache_audit_sha256']: raise ValueError('precommitted input changed')
 if sha(ROOT/c['weights'])!=c['weights_sha256']: raise ValueError('weight hash mismatch')
 audit=json.loads((DATA/'cache_audit.json').read_text());split=json.loads((DATA/'split_audit.json').read_text());old=json.loads((OLD/'summary.json').read_text());pre=json.loads((ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json').read_text())['preprocessing']
 if audit['status']!='completed' or sha(OLD/'config.json')!=audit['config_sha256'] or sha(DATA/'split_audit.json')!=audit['split_audit_sha256']:raise ValueError('old cache audit mismatch')
 for r in audit['samples']:
  if r['source'] not in c['sources'] or r['split'] not in ('train','val') or not r['cache_path'].startswith('data/interim/degradation/endpoints_exploration_v1/cache/'+r['source']+'/'+r['split']+'/'): raise ValueError('cache scope mismatch')
  if sha(ROOT/r['cache_path'])!=r['sha256']:raise ValueError('cache mismatch')
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 write(OUT/'run_started.json',{'config_sha256':sha(CONFIG),'runner_sha256':sha(Path(__file__)),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'scope':'only manifest train and development val; no main test or E4'})
 results={}; counts={'reused_training':0,'new_training_completed':0,'reused_evaluation':0,'new_evaluation_completed':0,'failed':0};commoninit=c['initial_model_sha256']
 for name in c['sources']:
  info=split['sources'][name];manifest=ROOT/info['selected_manifest']
  if sha(manifest)!=info['manifest_sha256']:raise ValueError('manifest mismatch')
  rows=list(csv.DictReader(manifest.open())); tr=[r for r in audit['samples'] if r['source']==name and r['split']=='train'];va=[r for r in audit['samples'] if r['source']==name and r['split']=='val'];raw=[r for r in rows if r['split']=='val']
  if (len(tr),len(va),len(raw))!=(237,71,71) or {r['filename'] for r in raw}!={r['filename'] for r in va}:raise ValueError('split counts/membership mismatch')
  for idx,scale in enumerate(c['train_scales_m']):
   t=time.monotonic();random.seed(17);np.random.seed(17);torch.manual_seed(17);torch.cuda.manual_seed_all(17)
   model,prov=build_deeplabv3plus('resnet50',ROOT/c['weights']);init=model_state_sha256(model)
   if init!=commoninit:raise ValueError('initialization mismatch')
   model.cuda();torch.cuda.reset_peak_memory_stats();key=name+'/'+str(scale);reuse=scale in (0.5,4.0)
   if reuse:
    prev=old['results'][key];cp=OLD/name/f'train_{scale}m'/'last.pt'
    if prev['status']!='completed' or prev['successful_updates']!=400 or prev['seed']!=17 or prev['initial_model_sha256']!=init or sha(cp)!=prev['checkpoint_sha256']: raise ValueError('old checkpoint invalid')
    state=torch.load(cp,map_location='cpu',weights_only=False)
    if state['successful_updates']!=400 or state['cache_audit_sha256']!=c['cache_audit_sha256'] or state['initial_model_sha256']!=init:raise ValueError('old checkpoint metadata mismatch')
    model.load_state_dict(state['model'],strict=True);matched=prev['evaluations'][str(scale)];counts['reused_training']+=1;counts['reused_evaluation']+=1; train_seconds=0
   else:
    train=CacheDataset(tr,idx,True,pre);opt=torch.optim.Adam(model.parameters(),lr=0.0001);epoch=1;position=0;history=[];ts=time.monotonic()
    print('TRAIN',key,flush=True)
    for step in range(1,401):
     inds,epoch,position=next_batch_indices(len(train),17,epoch,position,8);batch=[]
     for e,i in inds:train.set_epoch(e);batch.append(train[i])
     x,y,v=default_collate(batch);x,y,v=x.cuda(),y.cuda(),v.cuda();model.train();opt.zero_grad(set_to_none=True);loss=masked_dice_bce(model(x),y,v)
     if not torch.isfinite(loss):raise ValueError('nonfinite loss')
     loss.backward()
     if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise ValueError('nonfinite gradient')
     opt.step();history.append({'step':step,'loss':float(loss.detach()),'valid_pixels':int(v.sum())})
     if step%100==0:print('UPDATE',key,step,flush=True)
    train_seconds=time.monotonic()-ts;folder=OUT/name/f'train_{scale}m';folder.mkdir(parents=True,exist_ok=True);cp=folder/'last.pt'
    if cp.exists():raise FileExistsError(cp)
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'successful_updates':400,'sampler':{'epoch':epoch,'position':position},'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()},'config_sha256':sha(CONFIG),'cache_audit_sha256':sha(DATA/'cache_audit.json'),'initial_model_sha256':init},cp)
    write(folder/'history.json',history);counts['new_training_completed']+=1
    ts=time.monotonic();matched=evaluate(model,DataLoader(CacheDataset(va,idx,False,pre),batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce');matched_seconds=time.monotonic()-ts;counts['new_evaluation_completed']+=1
   ts=time.monotonic();original=evaluate(model,DataLoader(OriginalValidation(raw,va,pre,name),batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce');original_seconds=time.monotonic()-ts;counts['new_evaluation_completed']+=1
   result={'source':name,'training_scale_m':scale,'seed':17,'updates':400,'model_reused':reuse,'checkpoint':str(cp.relative_to(ROOT)),'checkpoint_sha256':sha(cp),'initial_model_sha256':init,'original_0.2m':original,'matched':matched,'matched_reused':reuse,'train_seconds':train_seconds,'matched_seconds':0 if reuse else matched_seconds,'original_seconds':original_seconds,'total_seconds':time.monotonic()-t,'peak_gpu_bytes':torch.cuda.max_memory_allocated()}
   write(OUT/name/f'train_{scale}m'/'result.json',result);results[key]=result;print('DONE',key,'original',original['confusion']['metrics']['iou'],'matched',matched['confusion']['metrics']['iou'],flush=True)
   del model;torch.cuda.empty_cache()
 write(OUT/'summary.json',{'status':'completed','config_sha256':sha(CONFIG),'counts':counts,'results':results,'elapsed_seconds':time.monotonic()-tstart,'scope':'single-seed development; no main test or E4','interpretation':'same-model matched vs original; not cross-model causal or formal evaluation'})
 print('COMPLETED',counts,'elapsed',round(time.monotonic()-tstart,2),flush=True)
if __name__=='__main__':
 try: main()
 except Exception as e:
  OUT.mkdir(parents=True,exist_ok=True);p=OUT/'failure.json'
  if not p.exists():write(p,{'exception':repr(e),'traceback':traceback.format_exc()})
  raise
