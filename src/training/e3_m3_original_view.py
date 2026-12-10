"""M3 baseline with EMA teacher on original image and labels mapped to student view."""
import torch
from torch import nn
from src.training.e3_ema_self_training import SelfTrainingEngine,pseudo_labels,target_loss
from src.training.segmentation_steps import masked_dice_bce


def transform_batch(tensor,geometry):
 out=[]
 for x,g in zip(tensor,geometry):
  h,v,k=map(int,g)
  if h not in (0,1) or v not in (0,1) or k not in (0,1,2,3):raise ValueError('unsupported geometry')
  if h:x=torch.flip(x,(-1,))
  if v:x=torch.flip(x,(-2,))
  if k:x=torch.rot90(x,k,(-2,-1))
  out.append(x)
 return torch.stack(out)


class M3OriginalViewEngine(SelfTrainingEngine):
 def losses(self,source_batch,target_batch=None):
  required={'image','valid','teacher_image','raw_rgb','raw_valid','geometry'}
  if target_batch is None or not required.issubset(target_batch) or set(target_batch)-required-{'sample_id','index'}:raise ValueError('Original-view unlabeled input required')
  if torch.is_autocast_enabled('cuda'):raise RuntimeError('FP32 required')
  self.student.train()
  if self.config.get('freeze_student_batchnorm',False):
   for module in self.student.modules():
    if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
  sc=self.config;source_logits=self.student(source_batch['image'])
  source=masked_dice_bce(source_logits,source_batch['label'],source_batch['valid'],sc['bce_weight'],sc['dice_weight'],sc['dice_smooth'])
  image=target_batch['image'];teacher_image=target_batch['teacher_image'];geometry=target_batch['geometry'];raw_valid=target_batch['raw_valid'].to(image.device)
  if not torch.equal(transform_batch(teacher_image,geometry),image) or not torch.equal(transform_batch(raw_valid,geometry),target_batch['valid']):raise ValueError('Original/student view misalignment')
  logits=self.teacher(teacher_image);labels,keep,stats=pseudo_labels(logits,raw_valid,sc['confidence_threshold'])
  labels=transform_batch(labels,geometry);keep=transform_batch(keep,geometry)
  target=target_loss(self.student(image),labels,keep,dice_smooth=sc['dice_smooth'],bce_weight=sc['bce_weight'],dice_weight=sc['dice_weight'])
  weight=self._weight();total=source+weight*target
  if not torch.isfinite(total):raise ValueError('nonfinite loss')
  return total,source,target,stats,weight
