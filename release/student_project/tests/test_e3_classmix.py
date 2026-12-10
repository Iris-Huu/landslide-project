import unittest
import numpy as np
import torch
from src.training.e3_classmix import classmix,ClassMixEngine
from tests.test_e3_ema_self_training import Tiny,M3Test,CONFIG
import json
class TestClassMix(unittest.TestCase):
 def test_validity_label_weight_and_empty(self):
  y=torch.tensor([[[[0.,1.],[1.,0.]]],[[[1.,1.],[1.,1.]]],[[[0.,0.],[0.,0.]]]])
  sv=torch.tensor([[[[1,1],[0,1]]],[[[1,1],[1,1]]],[[[0,0],[0,0]]]],dtype=torch.bool)
  tl=torch.tensor([[[[1.,0.],[1.,0.]]]]).expand(3,-1,-1,-1);tk=torch.tensor([[[[1,0],[0,1]]]],dtype=torch.bool).expand(3,-1,-1,-1)
  si=torch.ones(3,3,2,2);ti=torch.zeros_like(si)
  x,l,w,m,s=classmix(si,y,sv,ti,tl,tk,np.random.default_rng(10))
  self.assertTrue(torch.equal(x[:,0:1].bool(),m));self.assertTrue(torch.equal(l,torch.where(m,y,tl)));self.assertTrue(torch.equal(w,torch.where(m,sv,tk)))
  self.assertFalse(bool(m[0,0,1,0]));self.assertEqual(s['selected_classes'][1:], [1,None]);self.assertEqual(s['ignored_pixels'],int((~w).sum()))
  self.assertTrue(torch.equal(x,classmix(si,y,sv,ti,tl,tk,np.random.default_rng(10))[0]))
 def test_train_frozen_bn_and_disabled_path(self):
  fixture=M3Test();fixture.setUp();s,t=fixture.batches();cfg=json.loads(CONFIG.read_text());cfg.update(freeze_student_batchnorm=True,classmix_enabled=True)
  model=Tiny();engine=ClassMixEngine(model,torch.optim.Adam(model.parameters(),lr=.001),cfg,np.random.default_rng(5));before=model.bn.running_mean.clone()
  out=engine.step(s,t);self.assertEqual(out['successful_updates'],1);self.assertTrue(torch.equal(before,model.bn.running_mean));self.assertIn('classmix',out['pseudo_label_diagnostics'])
  cfg.update(classmix_enabled=False,mode='source_only');m=Tiny();e=ClassMixEngine(m,torch.optim.Adam(m.parameters(),lr=.001),cfg,np.random.default_rng(5));self.assertIsNone(e.step(s)['pseudo_label_diagnostics'])
if __name__=='__main__':unittest.main()
