"""Fixed-update multi-source training using explicitly frozen per-unit manifests."""
import csv,json,random
from pathlib import Path
import numpy as np
import torch
from src.metrics.checkpoint_evaluation import current_path,verified,read_tile,build_model
from src.training.exploratory import save_checkpoint,load_checkpoint,evaluate
from src.training.segmentation_steps import train_step
from src.data_audit.e2_common import sha

def read_manifest(spec,base):
 path=verified(current_path(spec['path'],base),spec['sha256'])
 with path.open(newline='',encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))

def train_mixed(config_path,unit,seed,output,device='cpu',resume=None):
 path=Path(config_path).resolve();cfg=json.loads(path.read_text());base=path.parent
 if cfg.get('execution_authorized') is not True:raise ValueError('Experiment design is draft; execution is disabled')
 n,steps=cfg['common_n'],cfg['max_updates']
 if not isinstance(n,int) or n<1 or not isinstance(steps,int) or steps<1:raise ValueError('Positive N and update budget required')
 if seed not in cfg['training_seeds']:raise ValueError('Unregistered model training seed')
 data_base=current_path(cfg.get('data_root','.'),base)
 if any(not isinstance(cfg[k],int) or cfg[k]<1 for k in ('batch_size','validate_every_updates','tile_size')):raise ValueError('Positive batch size, validation interval and tile size required')
 spec=cfg['units'][unit];rows=read_manifest(spec['train_manifest'],base);validation=read_manifest(cfg['validation_manifest'],base)
 if len(rows)!=n or not validation:raise ValueError('Manifest count does not match N, or missing validation')
 from collections import Counter
 if Counter(r['source'] for r in rows)!=Counter(spec['source_quotas']):raise ValueError('Source quota mismatch')
 keys=lambda rr:{(r['source'],r.get('filename',r.get('tile_path'))) for r in rr}
 if len(keys(rows))!=len(rows) or keys(rows)&keys(validation):raise ValueError('Duplicate training samples or validation leakage')
 output=current_path(output,Path.cwd());output.mkdir(parents=True,exist_ok=False)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
 model=build_model(cfg['model'],base).to(device);opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
 identity={'seed':seed,'unit':unit,'common_n':n,'source_quotas':spec['source_quotas'],'config_sha256':sha(path)}
 start=0;best=-1.;history=[]
 if resume:
  state=load_checkpoint(resume,model,opt,device)
  if state['config']!=identity:raise ValueError('Resume config differs from original training config')
  start=state['epoch'];best=state['best']
 def batch(selected):
  data=[read_tile(r,data_base,cfg['tile_size']) for r in selected]
  return (torch.from_numpy(np.stack([x for x,y,v in data])).float()/255,
          torch.from_numpy(np.stack([y for x,y,v in data])).unsqueeze(1).float(),
          torch.from_numpy(np.stack([v for x,y,v in data])).unsqueeze(1))
 if not 0 <= start < steps:raise ValueError('Resume is already complete or outside update budget')
 record={'status':'started','experiment':cfg['experiment'],'identity':identity,'sampling_seed':cfg['sampling_seed'],
         'training_seed':seed,'max_updates':steps,'resume':str(resume) if resume else None,'validation':[]}
 try:
  for step in range(start+1,steps+1):
   # Each full pass uses a reproducible permutation; resume independent of loader state.
   indices=[];bs=cfg['batch_size']
   for position in range((step-1)*bs,step*bs):
    epoch,index=divmod(position,n)
    indices.append(int(np.random.default_rng(seed+epoch).permutation(n)[index]))
   x,y,v=batch([rows[i] for i in indices]);train_step(model,opt,x.to(device),y.to(device),v.to(device),loss_kind='dice_bce')
   if step%cfg['validate_every_updates']==0 or step==steps:
    batches=(batch(validation[i:i+bs]) for i in range(0,len(validation),bs))
    values=evaluate(model,batches,device,loss_kind='dice_bce');score=values['confusion']['metrics']['iou']
    if score is None:raise ValueError('Validation IoU undefined')
    record['validation'].append({'update':step,'values':values})
    if score>best:
     best=score;save_checkpoint(output/'best.pt',model,opt,step,identity,best)
   save_checkpoint(output/'last.pt',model,opt,step,identity,best)
  record.update(status='completed',completed_updates=steps,best_validation_iou=best)
 except BaseException as exc:record.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
 finally:(output/'run.json').write_text(json.dumps(record,indent=2)+'\n')
 return record
