"""Optional online SAM refinement for existing EMA loss; no formal schedule."""
import numpy as np
import torch
from torch import nn
from src.training.e3_ema_self_training import SelfTrainingEngine,_preserve_rng,target_loss
from src.training.segmentation_steps import masked_dice_bce
from src.training.e3_sam2_refinement import refine
from src.training.e3_sam31_box_adapter import Sam31BoxAdapter

def release_sam_global_autocast(predictor):
 """Exit the pinned builder's two nested process-wide BF16 contexts in LIFO order.

 The official add_prompt path supplies its own scoped BF16 context. Call only
 after constructing this predictor outside any caller-owned autocast context.
 """
 predictor.bf16_context.__exit__(None,None,None)
 predictor.model.tracker.bf16_context.__exit__(None,None,None)
 if torch.is_autocast_enabled('cuda'):raise RuntimeError('CUDA autocast remains enabled after SAM construction')

def transform_mask(mask,geometry):
 a=np.asarray(mask);h,v,k=map(int,geometry)
 if h not in (0,1) or v not in (0,1) or k not in (0,1,2,3) or a.ndim!=2:raise ValueError('Only exact flip/quarter-turn geometry is supported; crop is not implemented')
 if h:a=np.flip(a,-1)
 if v:a=np.flip(a,-2)
 if k:a=np.rot90(a,k,axes=(-2,-1))
 return a.copy()

class OnlineSAMRefiner:
 def __init__(self,predictor,tau=.5,min_area=64):
  if not 0<=tau<=1:raise ValueError('Invalid candidate tau')
  self.predictor=predictor;self.tau=tau;self.min_area=min_area
  self.predictor.model.eval().requires_grad_(False)
 def __call__(self,rgb,prob,valid):
  if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[0]!=3:raise ValueError('SAM requires original RGB uint8 CHW')
  if self.predictor.model.training or any(p.requires_grad for p in self.predictor.model.parameters()):raise RuntimeError('SAM must be frozen and eval')
  with torch.inference_mode():
   adapter=Sam31BoxAdapter(self.predictor,np.transpose(rgb,(1,2,0)).copy())
   try:return refine(prob,valid,adapter,tau=self.tau,min_area=self.min_area,enabled=True)
   finally:adapter.close()

class M4EMAEngine(SelfTrainingEngine):
 """Independent switch; inherited step/save/restore and EMA rules unchanged."""
 def __init__(self,student,optimizer,config,refiner=None):
  super().__init__(student,optimizer,config)
  enabled=config.get('m4_enabled',False)
  if type(enabled) is not bool:raise ValueError('m4_enabled must be boolean')
  if enabled and (config['mode']!='self_training' or refiner is None or config['confidence_threshold']!=.95):raise ValueError('M4 needs EMA, SAM refiner and original .95 confidence')
  self.refiner=refiner
 def losses(self,source_batch,target_batch=None):
  if not self.config.get('m4_enabled',False):
   if target_batch is not None:target_batch={k:v for k,v in target_batch.items() if k in ('image','valid','sample_id','index','geometry')}
   return super().losses(source_batch,target_batch)
  required={'image','valid','teacher_image','raw_rgb','raw_valid','geometry'}
  allowed=required|{'sample_id','index'}
  if target_batch is None or not required.issubset(target_batch) or set(target_batch)-allowed:raise ValueError('M4 requires unlabeled raw and student views only')
  if target_batch['raw_rgb'].dtype!=torch.uint8 or target_batch['valid'].dtype!=torch.bool or target_batch['raw_valid'].dtype!=torch.bool:raise ValueError('Unexpected M4 image or mask dtype')
  if torch.is_autocast_enabled('cuda'):raise RuntimeError('Student and teacher must use FP32')
  self.student.train();sc=self.config
  if sc.get('freeze_student_batchnorm',False):
   for module in self.student.modules():
    if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
  source_logits=self.student(source_batch['image'])
  ls=masked_dice_bce(source_logits,source_batch['label'],source_batch['valid'],sc['bce_weight'],sc['dice_weight'],sc['dice_smooth'])
  image=target_batch['image'];raw_valid=target_batch['raw_valid'];teacher_image=target_batch['teacher_image'];geometry=target_batch['geometry']
  if image.shape!=teacher_image.shape or raw_valid.shape!=target_batch['valid'].shape or raw_valid.shape[0]!=image.shape[0]:raise ValueError('M4 view shape mismatch')
  teacher_logits=self.teacher(teacher_image)
  if teacher_logits.shape!=raw_valid.shape:raise ValueError('Teacher grid mismatch')
  probs=teacher_logits.sigmoid().detach().cpu().numpy();rgbs=target_batch['raw_rgb'].detach().cpu().numpy();valids=raw_valid.detach().cpu().numpy();geoms=geometry.detach().cpu().numpy()
  labels=[];keeps=[];details=[]
  with _preserve_rng(),torch.inference_mode():
   for i in range(len(rgbs)):
    h,v,k=map(int,geoms[i]);view=teacher_image[i]
    if h:view=torch.flip(view,(-1,))
    if v:view=torch.flip(view,(-2,))
    if k:view=torch.rot90(view,k,(-2,-1))
    if not torch.equal(view,image[i]):raise ValueError('Student image is not the transformed teacher image')
    result=self.refiner(rgbs[i],probs[i,0],valids[i,0]);label=transform_mask(result['mask'],geoms[i]);keep=transform_mask(result['loss_valid'],geoms[i]);viewvalid=transform_mask(valids[i,0],geoms[i])
    if not np.array_equal(viewvalid,target_batch['valid'][i,0].detach().cpu().numpy()) or np.any(keep&~viewvalid) or np.any(label&~keep):raise ValueError('M4 label/valid geometry mismatch')
    labels.append(label);keeps.append(keep)
    details.append({'teacher_components':result['teacher_components'],'boxes':result['boxes'],'candidate_masks':result['candidate_masks'],'accepted':len(result['accepted']),'rejected':sum(x['status']!='accepted' for x in result['records'])})
  pseudo=torch.as_tensor(np.stack(labels)[:,None],dtype=image.dtype,device=image.device);keep=torch.as_tensor(np.stack(keeps)[:,None],dtype=torch.bool,device=image.device)
  student_logits=self.student(image)
  if student_logits.shape!=pseudo.shape:raise ValueError('Student and pseudo-label grids differ')
  lt=target_loss(student_logits,pseudo,keep,dice_smooth=sc['dice_smooth'],bce_weight=sc['bce_weight'],dice_weight=sc['dice_weight']);weight=self._weight();total=ls+weight*lt
  if not torch.isfinite(total):raise ValueError('Nonfinite total loss')
  pos=int((keep&(pseudo==1)).sum());neg=int((keep&(pseudo==0)).sum());totalpix=keep.numel()
  stats={'valid_pixels':int(target_batch['valid'].sum()),'retained_pixels':pos+neg,'retained_positive':pos,'retained_negative':neg,'ignored_pixels':totalpix-pos-neg,'ignored_fraction':(totalpix-pos-neg)/totalpix,'details':details,'loss_normalization':'BCE mean over retained pixels plus soft Dice pooled across retained batch pixels; all ignored -> differentiable zero'}
  return total,ls,lt,stats,weight
