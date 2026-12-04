"""Four fixed-budget same-footprint resolution exploration runs; no test."""
import hashlib,json,random,time,traceback
from pathlib import Path
import numpy as np,torch
from torch.utils.data import Dataset,DataLoader,default_collate
from src.data.e2_training_v1 import ROOT
from src.data.geometric_augmentation import BASIC_GEOMETRY,apply_geometry,sample_geometry
from src.data.preprocessing import preprocess_rgb_uint8
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.fixed_updates import next_batch_indices,model_state_sha256
from src.training.segmentation_steps import masked_dice_bce
from src.training.exploratory import evaluate
from src.data_audit.e2_common import sha
EXP=ROOT/'experiments/resolution_endpoints_exploration_v1';DATA=ROOT/'data/interim/degradation/endpoints_exploration_v1'
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');q.replace(p)
class CacheDataset(Dataset):
 def __init__(self,records,scale,training,pre):self.rows=records;self.scale=scale;self.training=training;self.pre=pre;self.epoch=1
 def __len__(self):return len(self.rows)
 def set_epoch(self,n):self.epoch=n
 def __getitem__(self,i):
  path=ROOT/self.rows[i]['cache_path']
  with np.load(path,allow_pickle=False) as data:x=data['rgb'][self.scale].copy();y=data['label'].copy();v=data['valid'].copy()
  if self.training:x,y,v=apply_geometry(x,y,v,*sample_geometry(17,self.epoch,i))
  return torch.from_numpy(preprocess_rgb_uint8(x.copy(),self.pre).copy()),torch.from_numpy(y.copy()).unsqueeze(0).float(),torch.from_numpy(v.copy()).unsqueeze(0)
def main():
 c=json.loads((EXP/'config.json').read_text());audit=json.loads((DATA/'cache_audit.json').read_text());split=json.loads((DATA/'split_audit.json').read_text())
 if audit['status']!='completed' or audit['config_sha256']!=sha(EXP/'config.json') or audit['split_audit_sha256']!=sha(DATA/'split_audit.json'):raise ValueError('Precondition audit mismatch')
 if sha(ROOT/c['weights'])!=c['weights_sha256']:raise ValueError('Weight hash mismatch')
 if any(sha(ROOT/r['cache_path'])!=r['sha256'] for r in audit['samples']):raise ValueError('Cache hash mismatch')
 torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 pre=json.loads((ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json').read_text())['preprocessing'];results={};commoninit=None
 write(EXP/'run_provenance.json',{'config_sha256':sha(EXP/'config.json'),'cache_audit_sha256':sha(DATA/'cache_audit.json'),'split_audit_sha256':sha(DATA/'split_audit.json'),'weights_sha256':c['weights_sha256'],'runner_sha256':sha(Path(__file__)),'dataset_transform_sha256':sha(ROOT/'src/data/degradation.py'),'model_sha256':sha(ROOT/'src/models/deeplabv3plus.py'),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0)})
 for name in c['sources']:
  tr=[r for r in audit['samples'] if r['source']==name and r['split']=='train'];val=[r for r in audit['samples'] if r['source']==name and r['split']=='val']
  if len(tr)!=237 or len(val)!=71:raise ValueError('count mismatch')
  for trainidx in (0,3):
   scale=c['evaluation_scales_m'][trainidx];path=EXP/name/f'train_{scale}m';path.mkdir(parents=True,exist_ok=True)
   if (path/'summary.json').exists():raise FileExistsError('Refuse to replace '+str(path))
   random.seed(17);np.random.seed(17);torch.manual_seed(17);torch.cuda.manual_seed_all(17)
   train=CacheDataset(tr,trainidx,True,pre);model,prov=build_deeplabv3plus('resnet50',ROOT/c['weights']);init=model_state_sha256(model)
   if commoninit is None:commoninit=init
   if init!=commoninit:raise RuntimeError('Model initial state differs')
   model.cuda();opt=torch.optim.Adam(model.parameters(),lr=.0001);epoch=1;position=0;history=[];t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
   write(path/'config.json',{'parent_config_sha256':sha(EXP/'config.json'),'source':name,'training_scale_m':scale,'seed':17,'source_manifest_sha256':split['sources'][name]['manifest_sha256'],'initial_model_sha256':init,'weight_provenance':prov,'updates':400})
   print('START',name,scale,flush=True)
   for step in range(1,401):
    inds,epoch,position=next_batch_indices(len(train),17,epoch,position,8);batch=[]
    for e,i in inds:train.set_epoch(e);batch.append(train[i])
    x,y,v=default_collate(batch);x,y,v=x.cuda(),y.cuda(),v.cuda();model.train();opt.zero_grad(set_to_none=True);loss=masked_dice_bce(model(x),y,v)
    if not torch.isfinite(loss):raise ValueError('nonfinite loss')
    loss.backward()
    if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise ValueError('nonfinite gradient')
    opt.step();history.append({'step':step,'loss':float(loss.detach()),'valid_pixels':int(v.sum())})
    if step%50==0:print('UPDATE',name,scale,step,'loss',round(sum(x['loss'] for x in history[-50:])/50,5),flush=True);write(path/'history.json',history)
    if step%100==0:
     state={'model':model.state_dict(),'optimizer':opt.state_dict(),'successful_updates':step,'sampler':{'epoch':epoch,'position':position},'rng':{'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()},'config_sha256':sha(path/'config.json'),'cache_audit_sha256':sha(DATA/'cache_audit.json'),'initial_model_sha256':init}
     tmp=path/'last.pt.tmp';torch.save(state,tmp);tmp.replace(path/'last.pt');write(path/'status.json',{'status':'training','step':step,'checkpoint_sha256':sha(path/'last.pt')})
   evaluations={}
   for k,s in enumerate(c['evaluation_scales_m']):
    ds=CacheDataset(val,k,False,pre);e=evaluate(model,DataLoader(ds,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce');evaluations[str(s)]=e;print('EVAL',name,scale,s,'iou',e['confusion']['metrics']['iou'],flush=True)
   summary={'status':'completed','source':name,'training_scale_m':scale,'seed':17,'successful_updates':400,'initial_model_sha256':init,'checkpoint_sha256':sha(path/'last.pt'),'evaluations':evaluations,'elapsed_seconds':time.monotonic()-t0,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'validation_nonoverlap':True,'independent_test':False};write(path/'summary.json',summary);write(path/'status.json',{'status':'completed','step':400,'checkpoint_sha256':summary['checkpoint_sha256']});results[name+'/'+str(scale)]=summary
   del train,model,opt;torch.cuda.empty_cache()
 write(EXP/'summary.json',{'status':'completed','number_training_runs':len(results),'number_evaluation_groups':sum(len(v['evaluations']) for v in results.values()),'results':results,'same_initial_model':True,'limitations':['single-seed exploration','nominal GSD, synthetic antialias not measured PSF','within one relative reconstructed component per source','cross-dataset ground overlap not independently mapped','0.5 and 4 matched endpoints only']});print('ALL_COMPLETED',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:write(EXP/'failure.json',{'exception':repr(e),'traceback':traceback.format_exc()});raise
