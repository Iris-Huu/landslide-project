import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.training.e3_m4_online import M4EMAEngine,transform_mask
from src.training.e3_ema_self_training import SelfTrainingEngine
class Tiny(nn.Module):
 def __init__(self):super().__init__();self.conv=nn.Conv2d(3,1,1)
 def forward(self,x):return self.conv(x)
class M4Tests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(2);self.cfg=json.loads(Path('configs/protocols/current/e3_m3_ema_self_training_candidate_v1.json').read_text());self.cfg.update(freeze_student_batchnorm=True)
 def batches(self):
  x=torch.arange(3*4*4,dtype=torch.float32).reshape(1,3,4,4)/100;g=torch.tensor([[1,0,1]]);image=torch.rot90(torch.flip(x,(-1,)),1,(-2,-1));v=torch.ones((1,1,4,4),dtype=torch.bool);v[:,:,0,0]=False;vv=torch.rot90(torch.flip(v,(-1,)),1,(-2,-1));raw=torch.ones((1,3,4,4),dtype=torch.uint8)
  s={'image':x,'label':torch.zeros((1,1,4,4)),'valid':torch.ones_like(v)};t={'image':image,'valid':vv,'teacher_image':x,'raw_rgb':raw,'raw_valid':v,'geometry':g};return s,t
 def test_geometry_and_m4_step(self):
  s,t=self.batches();seen=[]
  def fake(rgb,p,v):
   seen.append((rgb.copy(),p.copy()));m=np.zeros((4,4),bool);m[1,2]=True;keep=m.copy();keep[2,1]=True
   return {'mask':m,'loss_valid':keep,'teacher_components':1,'boxes':1,'candidate_masks':1,'accepted':[1],'records':[{'status':'accepted'}]}
  torch.manual_seed(1);m=Tiny();engine=M4EMAEngine(m,torch.optim.Adam(m.parameters(),lr=.01),dict(self.cfg,m4_enabled=True),fake);before=m.conv.weight.detach().clone();out=engine.step(s,t)
  self.assertEqual(len(seen),1);self.assertEqual(out['successful_updates'],1);self.assertEqual(out['pseudo_label_diagnostics']['retained_positive'],1);self.assertEqual(out['pseudo_label_diagnostics']['retained_negative'],1);self.assertFalse(torch.equal(before,m.conv.weight));self.assertTrue(all(p.grad is None for p in engine.teacher.model.parameters()))
  bad=dict(t,image=t['teacher_image']);
  with self.assertRaisesRegex(ValueError,'transformed teacher'):engine.losses(s,bad)
 def test_all_ignore_zero_and_disabled_exact(self):
  s,t=self.batches()
  def empty(rgb,p,v):return {'mask':np.zeros((4,4),bool),'loss_valid':np.zeros((4,4),bool),'teacher_components':0,'boxes':0,'candidate_masks':0,'accepted':[],'records':[]}
  m=Tiny();engine=M4EMAEngine(m,torch.optim.Adam(m.parameters(),lr=.01),dict(self.cfg,m4_enabled=True),empty);out=engine.step(s,t);self.assertEqual(out['target_loss'],0.);self.assertEqual(out['pseudo_label_diagnostics']['retained_pixels'],0)
  torch.manual_seed(3);a=Tiny();b=copy.deepcopy(a);x=SelfTrainingEngine(a,torch.optim.Adam(a.parameters(),lr=.01),self.cfg);y=M4EMAEngine(b,torch.optim.Adam(b.parameters(),lr=.01),dict(self.cfg,m4_enabled=False));u=x.step(s,{'image':t['image'],'valid':t['valid'],'geometry':t['geometry']});v=y.step(s,t)
  self.assertEqual(u,v);self.assertTrue(all(torch.equal(z,b.state_dict()[k]) for k,z in a.state_dict().items()))
 def test_all_geometry_values(self):
  a=np.arange(16).reshape(4,4)
  for h in (0,1):
   for v in (0,1):
    for k in range(4):
     b=a
     if h:b=np.flip(b,-1)
     if v:b=np.flip(b,-2)
     b=np.rot90(b,k);np.testing.assert_array_equal(transform_mask(a,(h,v,k)),b)
  with self.assertRaises(ValueError):transform_mask(a,(0,0,4))
if __name__=='__main__':unittest.main()
