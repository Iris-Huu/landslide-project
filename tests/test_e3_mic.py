import numpy as np
import torch
from src.training.e3_mic import block_keep_mask,MICEngine
import src.training.e3_mic as micmod


def test_mask_grid_and_limits():
 x=torch.ones(2,3,128,128)
 assert block_keep_mask(x,np.random.default_rng(4),64,0).all()
 assert not block_keep_mask(x,np.random.default_rng(4),64,1).any()
 mask=block_keep_mask(x,np.random.default_rng(4),64,.7)
 for i in range(2):
  for y in (0,64):
   for z in (0,64):assert mask[i,0,y:y+64,z:z+64].unique().numel()==1


def test_teacher_target_validity_and_masked_inputs():
 model=torch.nn.Conv2d(3,1,1);torch.nn.init.zeros_(model.weight);torch.nn.init.zeros_(model.bias)
 cfg=dict(mode='self_training',pseudo_label_threshold=.5,confidence_threshold=.95,target_weight=1.,dice_smooth=1.,bce_weight=1.,dice_weight=1.,target_weight_warmup_successful_updates=0,ema_decay=.99)
 eng=MICEngine(model,torch.optim.Adam(model.parameters()),cfg,np.random.default_rng(4),np.random.default_rng(9),mask_ratio=1.)
 image=torch.rand(1,3,64,64);v=torch.ones(1,1,64,64,dtype=torch.bool);v[...,0,:]=False
 src={'image':image,'label':torch.zeros_like(v,dtype=torch.float),'valid':v};tgt={'image':image,'valid':v}
 old=micmod.strong_image;micmod.strong_image=lambda x,rng:x
 try:
  total,source,mixed,info,_=eng.losses(src,tgt)
  assert torch.isfinite(total) and info['mic']['loss']==0
  assert info['mic']['valid_pixels']==int(v.sum()) and info['mic']['confident_pixels']==0
  assert info['mic']['masked_pixels']==v.numel()
  total.backward();assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
  assert all(p.grad is None for p in eng.teacher.parameters())
 finally:micmod.strong_image=old


def test_all_ignored_skips_update():
 model=torch.nn.Conv2d(3,1,1)
 cfg=dict(mode='self_training',pseudo_label_threshold=.5,confidence_threshold=.95,target_weight=1.,dice_smooth=1.,bce_weight=1.,dice_weight=1.,target_weight_warmup_successful_updates=0,ema_decay=.99)
 eng=MICEngine(model,torch.optim.Adam(model.parameters()),cfg,np.random.default_rng(4),np.random.default_rng(9))
 img=torch.zeros(1,3,64,64);v=torch.zeros(1,1,64,64,dtype=torch.bool)
 old=micmod.strong_image;micmod.strong_image=lambda x,rng:x
 try:
  r=eng.step({'image':img,'label':v.float(),'valid':v},{'image':img,'valid':v})
  assert r['total_loss']==0 and r['successful_updates']==0 and not r['optimizer_step_executed']
  assert r['pseudo_label_diagnostics']['mic']['loss']==0
 finally:micmod.strong_image=old
