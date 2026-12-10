"""Binary ClassMix extension of the existing E3 EMA engine."""
import numpy as np
import torch
from torch import nn
from src.training.e3_ema_self_training import SelfTrainingEngine,pseudo_labels,target_loss
from src.training.segmentation_steps import masked_dice_bce

def classmix(source_image,source_label,source_valid,target_image,target_label,target_keep,rng):
 if source_image.shape!=target_image.shape or source_label.shape!=source_valid.shape or source_label.shape!=target_label.shape or source_label.shape!=target_keep.shape:raise ValueError('ClassMix shape mismatch')
 if source_valid.dtype!=torch.bool or target_keep.dtype!=torch.bool:raise ValueError('ClassMix validity must be boolean')
 if not torch.all((source_label==0)|(source_label==1)):raise ValueError('Binary labels required')
 masks=[];chosen=[]
 for y,v in zip(source_label,source_valid):
  present=[k for k in (0,1) if bool(((y==k)&v).any())]
  cls=int(rng.choice(present)) if len(present)==2 else present[0] if present else None
  masks.append((y==cls)&v if cls is not None else torch.zeros_like(v));chosen.append(cls)
 mask=torch.stack(masks)
 image=torch.where(mask.expand_as(source_image),source_image,target_image)
 label=torch.where(mask,source_label,target_label)
 weight=torch.where(mask,source_valid,target_keep)
 stats={'selected_classes':chosen,'source_contribution':int((mask&weight).sum()),'target_contribution':int((~mask&weight).sum()),'target_positive_contribution':int((~mask&weight&(target_label==1)).sum()),'target_negative_contribution':int((~mask&weight&(target_label==0)).sum()),'ignored_pixels':int((~weight).sum())}
 return image,label,weight,mask,stats

class ClassMixEngine(SelfTrainingEngine):
 def __init__(self,student,optimizer,config,rng):
  super().__init__(student,optimizer,config)
  if type(config.get('classmix_enabled')) is not bool:raise ValueError('Explicit classmix_enabled required')
  if config['classmix_enabled'] and config['mode']!='self_training':raise ValueError('ClassMix requires target data')
  self.mix_rng=rng
 def losses(self,source_batch,target_batch=None):
  if not self.config['classmix_enabled']:return super().losses(source_batch,target_batch)
  if target_batch is None or not {'image','valid'}.issubset(target_batch) or set(target_batch)-{'image','valid','sample_id','index','geometry'}:raise ValueError('Target must be unlabeled')
  self.student.train()
  if self.config.get('freeze_student_batchnorm',False):
   for module in self.student.modules():
    if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
  sc=self.config
  source_logits=self.student(source_batch['image'])
  ls=masked_dice_bce(source_logits,source_batch['label'],source_batch['valid'],sc['bce_weight'],sc['dice_weight'],sc['dice_smooth'])
  teacher_logits=self.teacher(target_batch['image']);pseudo,keep,stats=pseudo_labels(teacher_logits,target_batch['valid'],sc['confidence_threshold'])
  image,label,weight,mask,mixed=classmix(source_batch['image'],source_batch['label'],source_batch['valid'],target_batch['image'],pseudo,keep,self.mix_rng)
  logits=self.student(image)
  lt=target_loss(logits,label,weight,dice_smooth=sc['dice_smooth'],bce_weight=sc['bce_weight'],dice_weight=sc['dice_weight'])
  stats['classmix']=mixed
  total=ls+self._weight()*lt
  if not torch.isfinite(total):raise ValueError('Nonfinite mixed loss')
  return total,ls,lt,stats,self._weight()
