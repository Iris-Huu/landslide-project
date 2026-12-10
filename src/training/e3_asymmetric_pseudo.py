"""One-sided confidence sensitivity using the existing EMA training engine."""
import torch
from torch import nn
from src.training.e3_ema_self_training import SelfTrainingEngine,pseudo_labels,target_loss
from src.training.segmentation_steps import masked_dice_bce

def asymmetric_pseudo_labels(logits,valid):
 label,old_keep,stats=pseudo_labels(logits,valid,.95)
 with torch.no_grad():
  p=logits.detach().sigmoid();positive=valid&(p>=.90);negative=old_keep&~label.bool();keep=positive|negative
  n=stats['valid_pixels'];pos=int(positive.sum());neg=int(negative.sum());kept=pos+neg
  stats.update(retained_pixels=kept,retained_positive=pos,retained_negative=neg,retained_positive_fraction_of_valid=pos/n if n else None,retained_negative_fraction_of_valid=neg/n if n else None,retained_positive_fraction_of_retained=pos/kept if kept else None,retained_negative_fraction_of_retained=neg/kept if kept else None)
 return label,keep,stats

class AsymmetricEMAEngine(SelfTrainingEngine):
 def __init__(self,student,optimizer,config):
  super().__init__(student,optimizer,config)
  if config['mode']!='self_training' or config.get('positive_probability_threshold')!=.90 or config.get('negative_probability_threshold')!=.05 or config['confidence_threshold']!=.95:raise ValueError('Unexpected asymmetric threshold configuration')
 def losses(self,source_batch,target_batch=None):
  self.student.train();sc=self.config
  if sc.get('freeze_student_batchnorm',False):
   for module in self.student.modules():
    if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
  source_logits=self.student(source_batch['image'])
  ls=masked_dice_bce(source_logits,source_batch['label'],source_batch['valid'],sc['bce_weight'],sc['dice_weight'],sc['dice_smooth'])
  if target_batch is None or not {'image','valid'}.issubset(target_batch) or set(target_batch)-{'image','valid','sample_id','index','geometry'}:raise ValueError('Unlabeled target required')
  image=target_batch['image'];valid=target_batch['valid'];teacher_logits=self.teacher(image)
  pseudo,keep,stats=asymmetric_pseudo_labels(teacher_logits,valid);student_logits=self.student(image)
  if student_logits.shape!=teacher_logits.shape:raise ValueError('Student and teacher target grids differ')
  lt=target_loss(student_logits,pseudo,keep,dice_smooth=sc['dice_smooth'],bce_weight=sc['bce_weight'],dice_weight=sc['dice_weight']);weight=self._weight();total=ls+weight*lt
  if not torch.isfinite(total):raise ValueError('Nonfinite total loss')
  return total,ls,lt,stats,weight
