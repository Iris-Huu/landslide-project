"""M3 EMA self-training building blocks; no autonomous training or data access."""
import copy,hashlib,random
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.training.segmentation_steps import masked_dice_bce


def _rng_state():
 return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state().clone(),
         'cuda':[x.clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else None}

def _restore_rng(state):
 random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'].cpu())
 if state['cuda'] is not None:
  if not torch.cuda.is_available():raise RuntimeError('Checkpoint contains CUDA RNG but CUDA is unavailable')
  torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])

@contextmanager
def _preserve_rng():
 state=_rng_state()
 try:yield
 finally:_restore_rng(state)

class EMATeacher(nn.Module):
 """Independent frozen copy; floats EMA-updated, nonfloating buffers copied."""
 def __init__(self,student,decay=0.99):
  super().__init__()
  if not isinstance(decay,(int,float)) or not 0<=decay<1:raise ValueError('EMA decay must be in [0,1)')
  self.decay=float(decay);self.model=copy.deepcopy(student)
  for p in self.model.parameters():p.requires_grad_(False)
  self.train(False)
 def train(self,mode=True):
  super().train(False);self.model.eval();return self
 def forward(self,image):
  self.train(False)
  before={k:v.detach().clone() for k,v in self.model.named_buffers()}
  with _preserve_rng(),torch.no_grad():out=self.model(image)
  if any(not torch.equal(v,before[k]) for k,v in self.model.named_buffers()):raise RuntimeError('Teacher inference changed buffers')
  if self.training or self.model.training or any(p.requires_grad for p in self.model.parameters()):raise RuntimeError('Teacher mode/grad invariant violated')
  return out.detach()
 @torch.no_grad()
 def update_after_success(self,student):
  tp=dict(self.model.named_parameters());sp=dict(student.named_parameters());tb=dict(self.model.named_buffers());sb=dict(student.named_buffers())
  if tp.keys()!=sp.keys() or tb.keys()!=sb.keys():raise ValueError('Teacher and student states differ')
  for name,target in tp.items():
   source=sp[name].detach()
   if target.shape!=source.shape or target.dtype!=source.dtype:raise ValueError('Teacher/student parameter mismatch: '+name)
   if target.is_floating_point():target.mul_(self.decay).add_(source,alpha=1-self.decay)
   else:target.copy_(source)
  for name,target in tb.items():
   source=sb[name].detach()
   if target.shape!=source.shape or target.dtype!=source.dtype:raise ValueError('Teacher/student buffer mismatch: '+name)
   if target.is_floating_point():target.mul_(self.decay).add_(source,alpha=1-self.decay)
   else:target.copy_(source)
  self.train(False)


def pseudo_labels(teacher_logits,valid,threshold=0.95):
 """Positive and negative confidence filtering on the original target grid."""
 if teacher_logits.shape!=valid.shape or teacher_logits.ndim!=4 or teacher_logits.shape[1]!=1 or valid.dtype!=torch.bool:raise ValueError('Expected matching Bx1xHxW logits and boolean valid')
 if not isinstance(threshold,(float,int)) or not 0.5<=threshold<=1:raise ValueError('Confidence threshold must be in [0.5,1]')
 if not torch.isfinite(teacher_logits).all():raise ValueError('Nonfinite teacher logits')
 with torch.no_grad():
  p=torch.sigmoid(teacher_logits.detach());label=p>=0.5;confidence=torch.maximum(p,1-p);keep=valid&(confidence>=threshold)
  n=int(valid.sum());kept=int(keep.sum());positive=int((keep&label).sum());negative=int((keep&~label).sum())
  predicted_positive=int((valid&label).sum());edges=(.5,.6,.7,.8,.9,.95,1.)
  histogram=[int((valid&(confidence>=lo)&((confidence<hi) if j<len(edges)-2 else (confidence<=hi))).sum()) for j,(lo,hi) in enumerate(zip(edges[:-1],edges[1:]))]
  stats={'valid_pixels':n,'retained_pixels':kept,'retained_positive':positive,'retained_negative':negative,
    'retained_positive_fraction_of_valid':positive/n if n else None,'retained_negative_fraction_of_valid':negative/n if n else None,
    'retained_positive_fraction_of_retained':positive/kept if kept else None,'retained_negative_fraction_of_retained':negative/kept if kept else None,
    'teacher_predicted_positive':predicted_positive,'teacher_predicted_positive_fraction_of_valid':predicted_positive/n if n else None,
    'confidence_histogram_edges':list(edges),'confidence_histogram_counts':histogram}
 return label.to(dtype=teacher_logits.dtype).detach(),keep.detach(),stats


def target_loss(logits,pseudo,keep,*,dice_smooth=1.,bce_weight=1.,dice_weight=1.):
 if logits.shape!=pseudo.shape or logits.shape!=keep.shape or keep.dtype!=torch.bool:raise ValueError('Target tensors must match')
 if not torch.isfinite(logits).all():raise ValueError('Nonfinite student logits')
 if not bool(keep.any()):return logits.sum()*0.0
 return masked_dice_bce(logits,pseudo,keep,bce_weight,dice_weight,dice_smooth)


def initialize_student_from_d(student,checkpoint_path,expected_sha256,expected_model):
 """Load only an explicitly chosen, hash-verified D model; never select a seed."""
 path=Path(checkpoint_path);digest=hashlib.sha256()
 with path.open('rb') as f:
  for part in iter(lambda:f.read(1024*1024),b''):digest.update(part)
 if digest.hexdigest()!=expected_sha256:raise ValueError('D checkpoint SHA256 mismatch')
 checkpoint=torch.load(path,map_location='cpu',weights_only=False)
 if checkpoint['config'].get('unit')!='D' or checkpoint['config'].get('model')!=expected_model:raise ValueError('Expected explicitly specified D model checkpoint')
 student.load_state_dict(checkpoint['model'],strict=True)
 return {'path':str(path.resolve()),'sha256':expected_sha256,'model':expected_model,'seed':checkpoint['config'].get('seed')}


def build_e3_data(profile_path,augmentation,seed,*,m2_config_path=None,m2_enabled=False,mode='self_training'):
 """Expose existing labeled D and strictly unlabeled A interfaces; no loaders run."""
 from src.data.e3_training_v1 import E3UnlabeledTargetDataset
 from src.data.e3_m2_histogram import E3M2LabeledSourceDataset,CONFIG
 if mode not in ('self_training','source_only'):raise ValueError('Unsupported mode')
 source=E3M2LabeledSourceDataset(profile_path,augmentation,seed,m2_config_path or CONFIG)
 if type(m2_enabled) is not bool or source.enabled!=m2_enabled:raise ValueError('M2 enabled state differs from requested experiment configuration')
 target=E3UnlabeledTargetDataset(profile_path,augmentation,seed) if mode=='self_training' else None
 return source,target

class SelfTrainingEngine:
 """One update helper plus atomic shared checkpoint; caller owns data iteration."""
 def __init__(self,student,optimizer,config,scaler=None):
  self.student=student;self.optimizer=optimizer;self.config=copy.deepcopy(config);self.scaler=scaler
  if self.config.get('mode') not in ('source_only','self_training'):raise ValueError('Unsupported mode')
  if self.config.get('pseudo_label_threshold')!=0.5:raise ValueError('Binary threshold must be 0.5')
  if not isinstance(self.config.get('confidence_threshold'),(int,float)) or not 0.5<=self.config['confidence_threshold']<=1:raise ValueError('Invalid confidence threshold')
  for key in ('target_weight','dice_smooth','bce_weight','dice_weight'):
   if not isinstance(self.config.get(key),(int,float)) or not np.isfinite(self.config[key]) or self.config[key]<0:raise ValueError('Invalid '+key)
  if self.config['dice_smooth']<=0:raise ValueError('dice_smooth must be positive')
  if not isinstance(self.config.get('target_weight_warmup_successful_updates'),int) or self.config['target_weight_warmup_successful_updates']<0:raise ValueError('Invalid warmup')
  self.teacher=EMATeacher(student,self.config['ema_decay']);self.successful_updates=0
 def _weight(self):
  n=self.config['target_weight_warmup_successful_updates'];factor=min(1.,(self.successful_updates+1)/n) if n else 1.
  return float(self.config['target_weight'])*factor
 def losses(self,source_batch,target_batch=None):
  self.student.train();sc=self.config
  if sc.get('freeze_student_batchnorm',False):
   for module in self.student.modules():
    if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
  source_logits=self.student(source_batch['image'])
  ls=masked_dice_bce(source_logits,source_batch['label'],source_batch['valid'],sc['bce_weight'],sc['dice_weight'],sc['dice_smooth'])
  lt=source_logits.sum()*0.;stats=None;weight=self._weight() if sc['mode']=='self_training' else 0.
  if sc['mode']=='self_training':
   if target_batch is None or not {'image','valid'}.issubset(target_batch) or set(target_batch)-{'image','valid','sample_id','index','geometry'}:raise ValueError('Unlabeled target image and valid required; target labels forbidden')
   image=target_batch['image'];valid=target_batch['valid'];teacher_logits=self.teacher(image)
   pseudo,keep,stats=pseudo_labels(teacher_logits,valid,sc['confidence_threshold']);student_logits=self.student(image)
   if student_logits.shape!=teacher_logits.shape:raise ValueError('Student and teacher target grids differ')
   lt=target_loss(student_logits,pseudo,keep,dice_smooth=sc['dice_smooth'],bce_weight=sc['bce_weight'],dice_weight=sc['dice_weight'])
  total=ls+weight*lt
  if not torch.isfinite(total):raise ValueError('Nonfinite total loss')
  return total,ls,lt,stats,weight
 def step(self,source_batch,target_batch=None):
  self.optimizer.zero_grad(set_to_none=True);total,ls,lt,stats,weight=self.losses(source_batch,target_batch)
  if self.scaler is None:
   total.backward();grads=[p.grad for p in self.student.parameters() if p.grad is not None]
   if not grads or not all(torch.isfinite(g).all() for g in grads):raise ValueError('Nonfinite or missing student gradients')
   self.optimizer.step();success=True
  else:
   self.scaler.scale(total).backward();before=self.scaler.get_scale();self.scaler.step(self.optimizer);self.scaler.update();success=self.scaler.get_scale()>=before
  if success:self.successful_updates+=1;self.teacher.update_after_success(self.student)
  return {'source_loss':float(ls.detach()),'target_loss':float(lt.detach()),'total_loss':float(total.detach()),'target_weight':weight,
          'successful_updates':self.successful_updates,'optimizer_step_executed':success,'pseudo_label_diagnostics':stats}
 def save(self,path,*,extra=None):
  path=Path(path);state={'version':1,'student':self.student.state_dict(),'teacher':self.teacher.model.state_dict(),'optimizer':self.optimizer.state_dict(),
    'scaler':self.scaler.state_dict() if self.scaler is not None else None,'successful_updates':self.successful_updates,'rng':_rng_state(),
    'config':self.config,'extra':copy.deepcopy(extra)}
  tmp=path.with_name(path.name+'.tmp');torch.save(state,tmp);tmp.replace(path)
 def restore(self,path):
  state=torch.load(path,map_location='cpu',weights_only=False)
  if state['version']!=1 or state['config']!=self.config:raise ValueError('Checkpoint config/version mismatch')
  if (state['scaler'] is None)!=(self.scaler is None):raise ValueError('Checkpoint AMP scaler mismatch')
  self.student.load_state_dict(state['student'],strict=True);self.teacher.model.load_state_dict(state['teacher'],strict=True)
  self.optimizer.load_state_dict(state['optimizer'])
  if self.scaler is not None:self.scaler.load_state_dict(state['scaler'])
  self.successful_updates=state['successful_updates'];self.teacher.train(False);_restore_rng(state['rng'])
  return copy.deepcopy(state['extra'])
