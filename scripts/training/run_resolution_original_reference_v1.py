"""Two precommitted original-resolution reference runs; frozen train/val only."""
import csv,hashlib,json,random,time,traceback
from pathlib import Path
import numpy as np,torch
from torch.utils.data import Dataset,DataLoader,default_collate
from src.data.e2_training_v1 import ROOT
from src.data.geometric_augmentation import apply_geometry,sample_geometry
from src.data.preprocessing import preprocess_rgb_uint8
from src.metrics.checkpoint_evaluation import read_tile
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.fixed_updates import next_batch_indices,model_state_sha256
from src.training.segmentation_steps import masked_dice_bce
from src.training.exploratory import evaluate
from scripts.training.run_resolution_endpoints_exploration_v1 import CacheDataset
from scripts.training.run_resolution_paired_development_v1 import OriginalValidation
CFG=ROOT/'configs/protocols/current/resolution_original_reference_v1.json';DATA=ROOT/'data/interim/degradation/endpoints_exploration_v1';OUT=ROOT/'experiments/resolution_original_reference_v1';OLD=ROOT/'experiments/resolution_endpoints_exploration_v1'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
class OriginalTrain(Dataset):
 def __init__(self,rows,by_name,pre,source):
  self.pre=pre;self.epoch=1;self.samples=[]
  for a in rows:
   row=by_name[a['filename']]
   if row['split']!='train' or row['img_path']!=f"data/raw/CAS/{source}/img/{row['filename']}" or row['mask_path']!=f"data/raw/CAS/{source}/mask/{row['filename']}":raise ValueError('outside source training manifest')
   x,y,v=read_tile(row,ROOT,512)
   with np.load(ROOT/a['cache_path'],allow_pickle=False) as z:
    if not np.array_equal(y,z['label']) or not np.array_equal(v,z['valid']):raise ValueError('train label/valid mismatch')
   x=x.copy();x[:,~v]=0;self.samples.append((x,y,v))
 def __len__(self):return len(self.samples)
 def set_epoch(self,n):self.epoch=n
 def __getitem__(self,i):
  x,y,v=self.samples[i];x,y,v=apply_geometry(x,y,v,*sample_geometry(17,self.epoch,i))
  return torch.from_numpy(preprocess_rgb_uint8(x.copy(),self.pre).copy()),torch.from_numpy(y.copy()).unsqueeze(0).float(),torch.from_numpy(v.copy()).unsqueeze(0)
def main():
 t0=time.monotonic();c=json.loads(CFG.read_text());diagnostic=OUT/'input_chain_diagnostic.json';diag=json.loads(diagnostic.read_text());audit=json.loads((DATA/'cache_audit.json').read_text());split=json.loads((DATA/'split_audit.json').read_text());pre=json.loads((ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json').read_text())['preprocessing']
 if diag['status']!='completed' or diag['clear_implementation_error_found'] or diag['config_sha256']!=sha(CFG) or sha(ROOT/'scripts/training/check_resolution_input_chain_v1.py')!=c['diagnostic_runner_sha256']:raise ValueError('diagnostic prerequisite failed')
 if sha(DATA/'cache_audit.json')!=c['cache_audit_sha256'] or sha(DATA/'split_audit.json')!=c['split_audit_sha256'] or sha(OLD/'config.json')!=c['old_config_sha256'] or sha(ROOT/c['weights'])!=c['weights_sha256']:raise ValueError('input hashes mismatch')
 for r in audit['samples']:
  if r['source'] not in c['sources'] or r['split'] not in ('train','val') or not r['cache_path'].startswith('data/interim/degradation/endpoints_exploration_v1/cache/'+r['source']+'/'+r['split']+'/'):raise ValueError('cache scope mismatch')
  if sha(ROOT/r['cache_path'])!=r['sha256']:raise ValueError('cache hash mismatch')
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 write(OUT/'run_started.json',{'config_sha256':sha(CFG),'diagnostic_sha256':sha(diagnostic),'runner_sha256':sha(Path(__file__)),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)})
 results={}
 for name in c['sources']:
  path=DATA/(name+'.csv');assert sha(path)==split['sources'][name]['manifest_sha256'];rows=list(csv.DictReader(path.open()));train=[r for r in audit['samples'] if r['source']==name and r['split']=='train'];val=[r for r in audit['samples'] if r['source']==name and r['split']=='val'];raw=[r for r in rows if r['split']=='val'];by={r['filename']:r for r in rows}
  if (len(train),len(val),len(raw))!=(237,71,71) or {r['filename'] for r in val}!={r['filename'] for r in raw}:raise ValueError('invalid split counts')
  load_start=time.monotonic();ds=OriginalTrain(train,by,pre,name);preload=time.monotonic()-load_start
  random.seed(17);np.random.seed(17);torch.manual_seed(17);torch.cuda.manual_seed_all(17);model,prov=build_deeplabv3plus('resnet50',ROOT/c['weights']);init=model_state_sha256(model)
  if init!=c['initial_model_sha256']:raise ValueError('initial model mismatch')
  model.cuda();torch.cuda.reset_peak_memory_stats();opt=torch.optim.Adam(model.parameters(),lr=.0001);epoch=1;pos=0;history=[];ts=time.monotonic();print('TRAIN',name,flush=True)
  for step in range(1,401):
   inds,epoch,pos=next_batch_indices(len(ds),17,epoch,pos,8);batch=[]
   for e,i in inds:ds.set_epoch(e);batch.append(ds[i])
   x,y,v=default_collate(batch);x,y,v=x.cuda(),y.cuda(),v.cuda();model.train();opt.zero_grad(set_to_none=True);loss=masked_dice_bce(model(x),y,v)
   if not torch.isfinite(loss):raise ValueError('nonfinite loss')
   loss.backward()
   if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise ValueError('nonfinite gradient')
   opt.step();history.append({'step':step,'loss':float(loss.detach()),'valid_pixels':int(v.sum())})
   if step%100==0:print('UPDATE',name,step,flush=True)
  train_seconds=time.monotonic()-ts;folder=OUT/name/'train_0.2m';folder.mkdir(parents=True,exist_ok=True);cp=folder/'last.pt'
  if cp.exists():raise FileExistsError(cp)
  torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'successful_updates':400,'sampler':{'epoch':epoch,'position':pos},'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()},'config_sha256':sha(CFG),'cache_audit_sha256':sha(DATA/'cache_audit.json'),'initial_model_sha256':init},cp);write(folder/'history.json',history)
  evaluations={};eval_seconds={}
  for idx,scale in [(None,0.2),(0,.5),(1,1.),(2,2.),(3,4.)]:
   vds=OriginalValidation(raw,val,pre,name) if idx is None else CacheDataset(val,idx,False,pre);ts=time.monotonic();res=evaluate(model,DataLoader(vds,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce');eval_seconds[str(scale)]=time.monotonic()-ts;evaluations[str(scale)]=res;print('EVAL',name,scale,res['confusion']['metrics']['iou'],flush=True)
  result={'status':'completed','source':name,'seed':17,'training_scale_m':0.2,'successful_updates':400,'initial_model_sha256':init,'checkpoint':str(cp.relative_to(ROOT)),'checkpoint_sha256':sha(cp),'evaluations':evaluations,'preload_seconds':preload,'train_seconds':train_seconds,'evaluation_seconds':eval_seconds,'peak_gpu_bytes':torch.cuda.max_memory_allocated()};write(folder/'result.json',result);results[name]=result
  del model,opt,ds;torch.cuda.empty_cache()
 write(OUT/'summary.json',{'status':'completed','config_sha256':sha(CFG),'new_training_runs':2,'new_development_evaluations':10,'failed_runs':0,'results':results,'elapsed_seconds':time.monotonic()-t0,'limitations':['single seed, development only','same original footprint; simulated degradation is not measured sensor PSF','no main test or E4 access']});print('COMPLETED',round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.mkdir(parents=True,exist_ok=True);p=OUT/'failure.json'
  if not p.exists():write(p,{'exception':repr(e),'traceback':traceback.format_exc()})
  raise
