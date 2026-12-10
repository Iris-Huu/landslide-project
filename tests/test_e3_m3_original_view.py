import copy,json,random,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from src.training.e3_m3_original_view import M3OriginalViewEngine,transform_batch
from src.training.e3_m4_online import M4EMAEngine
from src.training.e3_sam2_refinement import refine
from src.training.e3_ema_self_training import _rng_state,_restore_rng

class Tiny(torch.nn.Module):
 def __init__(self):super().__init__();self.conv=torch.nn.Conv2d(3,1,1)
 def forward(self,x):return self.conv(x)

class OriginalViewTests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(2);self.cfg=json.loads(Path('configs/protocols/current/e3_m3_ema_self_training_candidate_v1.json').read_text());self.cfg['freeze_student_batchnorm']=True
  raw=torch.rand(2,3,8,8);g=torch.tensor([[1,0,1],[0,1,3]]);valid=torch.ones(2,1,8,8,dtype=torch.bool);valid[0,0,0,1]=False
  self.target={'image':transform_batch(raw,g),'valid':transform_batch(valid,g),'teacher_image':raw,'raw_rgb':(raw*255).byte(),'raw_valid':valid,'geometry':g}
  self.source={'image':raw,'label':(raw[:,0:1]>.5).float(),'valid':torch.ones_like(valid)}
 def test_no_refinement_matches_original_view_and_rng_isolated(self):
  torch.manual_seed(7);a=Tiny();b=copy.deepcopy(a)
  e=M3OriginalViewEngine(a,torch.optim.Adam(a.parameters(),lr=.0001),self.cfg)
  def passthrough(rgb,p,v):
   random.random();np.random.random();torch.rand(1)
   return refine(p,v,None,enabled=False)
  f=M4EMAEngine(b,torch.optim.Adam(b.parameters(),lr=.0001),dict(self.cfg,m4_enabled=True),passthrough)
  state=_rng_state();u=e.step(self.source,self.target);after=_rng_state();_restore_rng(state);v=f.step(self.source,self.target);after2=_rng_state()
  self.assertAlmostEqual(u['source_loss'],v['source_loss'],places=6);self.assertAlmostEqual(u['target_loss'],v['target_loss'],places=6)
  self.assertTrue(all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict()))
  self.assertTrue(torch.equal(after['torch'],after2['torch']));self.assertEqual(after['python'],after2['python']);self.assertTrue(np.array_equal(after['numpy'][1],after2['numpy'][1]))
  self.assertTrue(all(p.grad is None for p in f.teacher.parameters()))
 def test_geometry_guard_and_restore_next_step(self):
  torch.manual_seed(11);a=Tiny();e=M3OriginalViewEngine(a,torch.optim.Adam(a.parameters(),lr=.0001),self.cfg)
  with self.assertRaisesRegex(ValueError,'misalignment'):e.losses(self.source,dict(self.target,image=self.target['teacher_image']))
  e.step(self.source,self.target)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'state.pt';e.save(p,extra={'cursor':8});r=e.step(self.source,self.target);expected=copy.deepcopy(a.state_dict());e.restore(p);s=e.step(self.source,self.target)
   self.assertEqual(r,s);self.assertTrue(all(torch.equal(expected[k],a.state_dict()[k]) for k in expected))
