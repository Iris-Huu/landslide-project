"""Frozen 3-seed resolution development: 20 new fits, 52 new evaluations."""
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
CFG=ROOT/'configs/protocols/current/resolution_three_seed_development_v1.json';DATA=ROOT/'data/interim/degradation/endpoints_exploration_v1';OUT=ROOT/'experiments/resolution_three_seed_development_v1';scales=[0.2,0.5,1.0,2.0,4.0]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():raise FileExistsError(p)
 with p.open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def atomic(p,obj):
 q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');q.replace(p)
class ResolutionTrain(Dataset):
 def __init__(self,records,raw_by_name,pre,source,seed,idx):
  self.rows=records;self.pre=pre;self.seed=seed;self.idx=idx;self.epoch=1;self.original=[]
  if idx is None:
   for a in records:
    r=raw_by_name[a['filename']]
    if r['split']!='train' or r['img_path']!=f"data/raw/CAS/{source}/img/{r['filename']}" or r['mask_path']!=f"data/raw/CAS/{source}/mask/{r['filename']}":raise ValueError('input outside train manifest')
    x,y,v=read_tile(r,ROOT,512)
    with np.load(ROOT/a['cache_path'],allow_pickle=False) as z:
     if not np.array_equal(y,z['label']) or not np.array_equal(v,z['valid']):raise ValueError('training label/valid mismatch')
    x=x.copy();x[:,~v]=0;self.original.append((x,y,v))
 def __len__(self):return len(self.rows)
 def set_epoch(self,n):self.epoch=n
 def __getitem__(self,i):
  if self.idx is None:x,y,v=self.original[i]
  else:
   with np.load(ROOT/self.rows[i]['cache_path'],allow_pickle=False) as z:x=z['rgb'][self.idx].copy();y=z['label'].copy();v=z['valid'].copy()
  x,y,v=apply_geometry(x,y,v,*sample_geometry(self.seed,self.epoch,i))
  return torch.from_numpy(preprocess_rgb_uint8(x.copy(),self.pre).copy()),torch.from_numpy(y.copy()).unsqueeze(0).float(),torch.from_numpy(v.copy()).unsqueeze(0)
def expected(seed):
 epoch=1;pos=0;order=hashlib.sha256();geo=hashlib.sha256()
 for step in range(1,401):
  inds,epoch,pos=next_batch_indices(237,seed,epoch,pos,8)
  for e,i in inds:
   h,v,k=sample_geometry(seed,e,i);order.update(f'{e},{i}\n'.encode());geo.update(f'{e},{i},{int(h)},{int(v)},{k}\n'.encode())
 return order.hexdigest(),geo.hexdigest()
def main():
 t0=time.monotonic();c=json.loads(CFG.read_text());OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'run_started.json').exists():raise FileExistsError('Refuse to replace an existing run')
 for path,h in c['input_sha256'].items():
  if sha(ROOT/path)!=h:raise ValueError('input hash mismatch '+path)
 audit=json.loads((DATA/'cache_audit.json').read_text());split=json.loads((DATA/'split_audit.json').read_text());pre=json.loads((ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json').read_text())['preprocessing'];orig=json.loads((ROOT/'experiments/resolution_original_reference_v1/summary.json').read_text());pair=json.loads((ROOT/'experiments/resolution_paired_development_v1/summary.json').read_text())
 for r in audit['samples']:
  if r['source'] not in c['sources'] or r['split'] not in ('train','val') or not r['cache_path'].startswith('data/interim/degradation/endpoints_exploration_v1/cache/'+r['source']+'/'+r['split']+'/'):raise ValueError('cache scope mismatch')
  if sha(ROOT/r['cache_path'])!=r['sha256']:raise ValueError('cache mismatch')
 reused={}
 for name in c['sources']:
  for scale in scales:
   x=orig['results'][name] if scale==.2 else pair['results'][name+'/'+str(scale)];cp=ROOT/x['checkpoint']
   if sha(cp)!=x['checkpoint_sha256'] or x['initial_model_sha256']!=c['seed17_initial_model_sha256']:raise ValueError('seed17 checkpoint mismatch')
   if scale==.2:
    if x['successful_updates']!=400:raise ValueError('seed17 step mismatch')
    ev=x['evaluations']
   else:
    if x['updates']!=400:raise ValueError('seed17 step mismatch')
    ev={'0.2':x['original_0.2m'],str(scale):x['matched']}
   for e in ev.values():
    if e['confusion']['samples']!=71 or e['threshold']!=.5:raise ValueError('seed17 evaluation mismatch')
   reused[name+'/'+str(scale)]={'checkpoint':x['checkpoint'],'checkpoint_sha256':x['checkpoint_sha256'],'initial_model_sha256':x['initial_model_sha256'],'evaluations':ev,'trace':'old scripts deterministic by seed+epoch+index; observed trajectory not independently logged; expected reconstruction only'}
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 write(OUT/'run_started.json',{'config_sha256':sha(CFG),'runner_sha256':sha(Path(__file__)),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'seed17_reuse':reused,'seed17_reconstructed_trace':expected(17),'scope':'only frozen two-source train and dev val; no main test or E4'})
 all_results={};global_init={};traces={};new_eval=0;new_train=0
 for name in c['sources']:
  manifest=DATA/(name+'.csv')
  if sha(manifest)!=split['sources'][name]['manifest_sha256']:raise ValueError('manifest mismatch')
  rows=list(csv.DictReader(manifest.open()));train=[r for r in audit['samples'] if r['source']==name and r['split']=='train'];val=[r for r in audit['samples'] if r['source']==name and r['split']=='val'];raw=[r for r in rows if r['split']=='val'];by={r['filename']:r for r in rows}
  if (len(train),len(val),len(raw))!=(237,71,71) or {r['filename'] for r in val}!={r['filename'] for r in raw}:raise ValueError('manifest membership mismatch')
  for seed in [42,123]:
   for idx,scale in enumerate(scales):
    key=f'{name}/seed{seed}/{scale}';folder=OUT/name/f'seed{seed}'/f'train_{scale}m';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'last.pt').exists() or (folder/'result.json').exists():raise FileExistsError('existing output '+str(folder))
    t=time.monotonic();ds=ResolutionTrain(train,by,pre,name,seed,None if idx==0 else idx-1);preload=time.monotonic()-t
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);model,prov=build_deeplabv3plus('resnet50',ROOT/c['weights']);init=model_state_sha256(model)
    if seed in global_init and init!=global_init[seed]:raise ValueError('initialization mismatch between same-seed runs')
    global_init[seed]=init;model.cuda();torch.cuda.reset_peak_memory_stats();opt=torch.optim.Adam(model.parameters(),lr=.0001);epoch=1;pos=0;history=[];order=hashlib.sha256();geo=hashlib.sha256();ts=time.monotonic();print('TRAIN',key,flush=True)
    for step in range(1,401):
     inds,epoch,pos=next_batch_indices(len(ds),seed,epoch,pos,8);batch=[]
     for e,i in inds:
      h,v,k=sample_geometry(seed,e,i);order.update(f'{e},{i}\n'.encode());geo.update(f'{e},{i},{int(h)},{int(v)},{k}\n'.encode());ds.set_epoch(e);batch.append(ds[i])
     x,y,v=default_collate(batch);x,y,v=x.cuda(),y.cuda(),v.cuda();model.train();opt.zero_grad(set_to_none=True);loss=masked_dice_bce(model(x),y,v)
     if not torch.isfinite(loss):raise ValueError('nonfinite loss')
     loss.backward()
     if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise ValueError('nonfinite gradient')
     opt.step();history.append({'step':step,'loss':float(loss.detach()),'valid_pixels':int(v.sum())})
     if step%100==0:
      state={'model':model.state_dict(),'optimizer':opt.state_dict(),'successful_updates':step,'sampler':{'epoch':epoch,'position':pos},'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()},'config_sha256':sha(CFG),'initial_model_sha256':init,'order_sha256_so_far':order.hexdigest(),'geometry_sha256_so_far':geo.hexdigest(),'source':name,'seed':seed,'scale':scale,'history':history}
      cp=folder/'last.pt';tmp=folder/'last.pt.tmp';torch.save(state,tmp);tmp.replace(cp);atomic(folder/'status.json',{'status':'training','step':step,'checkpoint_sha256':sha(cp)});print('UPDATE',key,step,flush=True)
    train_seconds=time.monotonic()-ts;actual=(order.hexdigest(),geo.hexdigest());exp=expected(seed)
    if actual!=exp:raise ValueError('actual trajectory mismatch')
    traces[key]={'sample_order_sha256':actual[0],'geometry_trace_sha256':actual[1],'matches_seed_expected':True,'initial_model_sha256':init};new_train+=1;evals={};eval_seconds={}
    requested=[(None,.2)]+([(i-1,s) for i,s in enumerate(scales) if i>0] if scale==.2 else [(idx-1,scale)])
    for vi,evscale in requested:
     vds=OriginalValidation(raw,val,pre,name) if vi is None else CacheDataset(val,vi,False,pre);ts=time.monotonic();v=evaluate(model,DataLoader(vds,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce');evals[str(evscale)]=v;eval_seconds[str(evscale)]=time.monotonic()-ts;new_eval+=1;print('EVAL',key,evscale,flush=True)
    result={'status':'completed','source':name,'seed':seed,'training_scale_m':scale,'successful_updates':400,'checkpoint':str(cp.relative_to(ROOT)),'checkpoint_sha256':sha(cp),'initial_model_sha256':init,'trace':traces[key],'evaluations':evals,'preload_seconds':preload,'train_seconds':train_seconds,'evaluation_seconds':eval_seconds,'peak_gpu_bytes':torch.cuda.max_memory_allocated()};write(folder/'result.json',result);atomic(folder/'status.json',{'status':'completed','step':400,'checkpoint_sha256':result['checkpoint_sha256']});all_results[key]=result
    del model,opt,ds;torch.cuda.empty_cache()
 if (new_train,new_eval)!=(20,52):raise ValueError('unexpected run counts')
 write(OUT/'summary.json',{'status':'completed','config_sha256':sha(CFG),'seed17_reused_models':len(reused),'seed17_reused_evaluations':sum(len(x['evaluations']) for x in reused.values()),'new_trainings':new_train,'new_evaluations':new_eval,'failures':0,'initial_state_by_seed':global_init,'trace_audit':traces,'results':all_results,'elapsed_seconds':time.monotonic()-t0,'limitations':['seed17 exploratory observation predates repetition plan','single development region per source','fixed budget and synthetic degradation','no test or E4']});print('ALL_COMPLETED',new_train,new_eval,'seconds',round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  OUT.mkdir(parents=True,exist_ok=True);p=OUT/'failure.json'
  if not p.exists():write(p,{'exception':repr(e),'traceback':traceback.format_exc()})
  raise
