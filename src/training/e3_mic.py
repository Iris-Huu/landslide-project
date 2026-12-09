"""MIC consistency branch for project DACS; base DACS path is unchanged."""
import numpy as np
import torch
import torch.nn.functional as F
from src.training.e3_dacs import DACSEngine, strong_image, weighted_mixed_loss
from src.training.e3_ema_self_training import _preserve_rng


def block_keep_mask(image, rng, block_size=64, mask_ratio=.7):
    if image.ndim!=4 or block_size<1 or not 0<=mask_ratio<=1:
        raise ValueError('invalid block mask configuration')
    b,_,h,w=image.shape
    gh,gw=round(h/block_size),round(w/block_size)
    if min(gh,gw)<1:raise ValueError('image smaller than mask grid')
    keep=torch.from_numpy((rng.random((b,1,gh,gw))>mask_ratio).astype(np.float32)).to(image.device)
    return F.interpolate(keep,size=(h,w),mode='nearest').bool()


class MICEngine(DACSEngine):
    def __init__(self,student,optimizer,config,mix_rng,mic_rng,enabled=True,block_size=64,mask_ratio=.7,mic_weight=1.):
        super().__init__(student,optimizer,config,mix_rng)
        self.mic_rng=mic_rng;self.mic_enabled=enabled;self.block_size=block_size;self.mask_ratio=mask_ratio;self.mic_weight=mic_weight
        if not isinstance(enabled,bool) or mic_weight<0:raise ValueError('invalid MIC settings')

    def losses(self,source_batch,target_batch=None):
        total,source,mixed,stats,weight=super().losses(source_batch,target_batch)
        if not self.mic_enabled:return total,source,mixed,stats,weight
        image=target_batch['image'];valid=target_batch['valid']
        logits=self.teacher(image);p=logits.sigmoid();labels=(p>=.5).to(logits.dtype)
        confident=(torch.maximum(p,1-p)>=self.config['confidence_threshold']) & valid
        nvalid=valid.sum(dim=(1,2,3),keepdim=True)
        q=confident.sum(dim=(1,2,3),keepdim=True)/nvalid.clamp_min(1)
        q=torch.where(nvalid>0,q,torch.zeros_like(q)).to(logits.dtype)
        # MIC RNG is independent; preserve torch RNG so additional student forward
        # does not advance the base path's stochastic model RNG.
        with _preserve_rng():
            augmented=strong_image(image,self.mic_rng)
            keep=block_keep_mask(image,self.mic_rng,self.block_size,self.mask_ratio)
            masked=augmented*keep.to(image.dtype)
            masked_logits=self.student(masked)
        mic=weighted_mixed_loss(masked_logits,labels,valid,q.expand_as(logits),self.config['dice_smooth'])
        stats['mic']={'loss':float(mic.detach()),'weight':self.mic_weight,
            'masked_pixels':int((~keep).sum()),'total_pixels':keep.numel(),
            'valid_pixels':int(valid.sum()),'confident_pixels':int(confident.sum()),
            'pseudo_positive':int((valid & (labels>0)).sum())}
        return total+self.mic_weight*mic,source,mixed,stats,weight
