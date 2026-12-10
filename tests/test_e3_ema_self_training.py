import copy,json,random,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.training.e3_ema_self_training import EMATeacher,SelfTrainingEngine,pseudo_labels,target_loss,initialize_student_from_d
import hashlib

CONFIG=Path('configs/protocols/current/e3_m3_ema_self_training_candidate_v1.json')

class Tiny(nn.Module):
 def __init__(self):
  super().__init__();self.conv=nn.Conv2d(1,1,1);self.bn=nn.BatchNorm2d(1);self.drop=nn.Dropout2d(.3)
 def forward(self,x):return self.conv(self.drop(self.bn(x)))

class RandomInEval(Tiny):
 def forward(self,x):
  random.random();np.random.random();torch.rand(1)
  return super().forward(x)

class FakeOverflow:
 def __init__(self):self.current=8.
 def scale(self,loss):return loss
 def get_scale(self):return self.current
 def step(self,optimizer):pass
 def update(self):self.current/=2
 def state_dict(self):return {'scale':self.current}
 def load_state_dict(self,d):self.current=d['scale']

class M3Test(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(2);random.seed(4);np.random.seed(4);torch.manual_seed(4);self.cfg=json.loads(CONFIG.read_text())
 def batches(self):
  source={'image':torch.tensor([[[[.2,.7],[1.2,-.3]]]]),'label':torch.tensor([[[[0.,1.],[1.,0.]]]]),'valid':torch.ones((1,1,2,2),dtype=torch.bool)}
  target={'image':torch.tensor([[[[.3,.5],[.7,1.]]]]),'valid':torch.ones((1,1,2,2),dtype=torch.bool)}
  return source,target
 def test_optional_frozen_student_bn_for_all_modes(self):
  source,target=self.batches()
  for mode in ('source_only','self_training'):
   cfg=dict(self.cfg,mode=mode,freeze_student_batchnorm=True)
   student=Tiny();engine=SelfTrainingEngine(student,torch.optim.Adam(student.parameters(),lr=.01),cfg)
   before={k:v.clone() for k,v in student.bn.named_buffers()}
   engine.step(source,target if mode=='self_training' else None)
   self.assertTrue(all(torch.equal(v,before[k]) for k,v in student.bn.named_buffers()))
   self.assertTrue(student.bn.weight.requires_grad);self.assertIsNotNone(student.bn.weight.grad)
   self.assertTrue(student.training);self.assertFalse(student.bn.training)
 def test_teacher_initialization_inference_rng_and_bn(self):
  student=RandomInEval();student.train();teacher=EMATeacher(student,.99)
  self.assertTrue(all(torch.equal(t,student.state_dict()[k]) for k,t in teacher.model.state_dict().items()))
  self.assertFalse(teacher.training);self.assertFalse(teacher.model.training);self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
  py=random.getstate();n=np.random.get_state();t=torch.get_rng_state().clone();before={k:v.clone() for k,v in teacher.model.state_dict().items()}
  result=teacher(torch.ones(1,1,2,2));self.assertFalse(result.requires_grad);self.assertEqual(random.getstate(),py);nnn=np.random.get_state();self.assertEqual(n[0],nnn[0]);self.assertTrue(np.array_equal(n[1],nnn[1]));self.assertEqual(n[2:],nnn[2:]);self.assertTrue(torch.equal(t,torch.get_rng_state()))
  self.assertTrue(all(torch.equal(v,before[k]) for k,v in teacher.model.state_dict().items()));teacher.train(True);self.assertFalse(teacher.model.training)
 def test_ema_floating_and_integer_rules(self):
  s=Tiny();t=EMATeacher(s,.75)
  with torch.no_grad():
   s.conv.weight.fill_(2);t.model.conv.weight.fill_(0)
   s.bn.running_mean.fill_(8);t.model.bn.running_mean.fill_(4)
   s.bn.num_batches_tracked.fill_(7);t.model.bn.num_batches_tracked.fill_(1)
  t.update_after_success(s)
  self.assertTrue(torch.allclose(t.model.conv.weight,torch.full_like(t.model.conv.weight,.5)))
  self.assertTrue(torch.allclose(t.model.bn.running_mean,torch.full_like(t.model.bn.running_mean,5.)))
  self.assertEqual(int(t.model.bn.num_batches_tracked),7)
 def test_pseudo_positive_negative_invalid_and_no_target_grad(self):
  p=torch.tensor([[[[.99,.01,.8,.2,.99]]]]);logits=torch.logit(p).requires_grad_();valid=torch.tensor([[[[True,True,True,True,False]]]])
  labels,mask,stats=pseudo_labels(logits,valid,.95)
  self.assertEqual(labels.tolist(),[[[[1.,0.,1.,0.,1.]]]]);self.assertEqual(mask.tolist(),[[[[True,True,False,False,False]]]])
  self.assertEqual((stats['valid_pixels'],stats['retained_positive'],stats['retained_negative']),(4,1,1));self.assertEqual(stats['teacher_predicted_positive'],2);self.assertEqual(sum(stats['confidence_histogram_counts']),4)
  self.assertFalse(labels.requires_grad);self.assertFalse(mask.requires_grad)
  partial=torch.zeros_like(p,requires_grad=True);loss=target_loss(partial,labels,mask);loss.backward();self.assertTrue(torch.equal(partial.grad[~mask],torch.zeros_like(partial.grad[~mask])))
  _,none,empty_stats=pseudo_labels(logits,torch.zeros_like(valid),.95);self.assertFalse(bool(none.any()));self.assertEqual(empty_stats['valid_pixels'],0);self.assertIsNone(empty_stats['teacher_predicted_positive_fraction_of_valid'])
  z=torch.randn(1,1,1,5,requires_grad=True);empty=target_loss(z,labels,torch.zeros_like(mask));self.assertTrue(torch.isfinite(empty));self.assertEqual(float(empty.detach()),0.);empty.backward();self.assertTrue(torch.equal(z.grad,torch.zeros_like(z)))
  self.assertIsNone(logits.grad)
 def test_source_target_grad_and_amp_skip(self):
  s=Tiny();s.drop.p=0.
  with torch.no_grad():s.conv.bias.fill_(4)
  e=SelfTrainingEngine(s,torch.optim.SGD(s.parameters(),lr=.01),self.cfg);source,target=self.batches()
  _,ls,lt,stats,_=e.losses(source,target);self.assertGreater(stats['retained_pixels'],0)
  e.optimizer.zero_grad(set_to_none=True);ls.backward();self.assertGreater(float(s.conv.weight.grad.abs().sum()),0.)
  e.optimizer.zero_grad(set_to_none=True);_,_,lt,_,_=e.losses(source,target);lt.backward();self.assertGreater(float(s.conv.weight.grad.abs().sum()),0.);self.assertTrue(all(p.grad is None for p in e.teacher.parameters()))
  result=e.step(source,target);self.assertTrue(result['optimizer_step_executed']);self.assertEqual(e.successful_updates,1)
  with self.assertRaisesRegex(ValueError,'target labels forbidden'):e.losses(source,{**target,'labels':torch.zeros_like(target['valid'])})
  s2=Tiny();opt=torch.optim.SGD(s2.parameters(),lr=.01);skip=SelfTrainingEngine(s2,opt,self.cfg,FakeOverflow());before={k:v.clone() for k,v in skip.teacher.model.state_dict().items()}
  result=skip.step(source,target);self.assertFalse(result['optimizer_step_executed']);self.assertEqual(skip.successful_updates,0);self.assertTrue(all(torch.equal(v,before[k]) for k,v in skip.teacher.model.state_dict().items()))
 def test_restore_and_source_only(self):
  cfg=dict(self.cfg);cfg['mode']='source_only';s=Tiny();e=SelfTrainingEngine(s,torch.optim.Adam(s.parameters(),lr=.01),cfg);source,_=self.batches()
  r=e.step(source);self.assertEqual(r['target_loss'],0.);self.assertIsNone(r['pseudo_label_diagnostics']);self.assertEqual(r['successful_updates'],1)
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'last.pt';e.save(path,extra={'source_cursor':3});saved={k:v.clone() for k,v in e.teacher.model.state_dict().items()};student_saved={k:v.clone() for k,v in e.student.state_dict().items()};opt_saved=copy.deepcopy(e.optimizer.state_dict());python_state=random.getstate();numpy_state=np.random.get_state();torch_state=torch.get_rng_state().clone()
   _=random.random();_=np.random.random();_=torch.rand(1)
   for p in e.teacher.model.parameters():p.data.add_(10)
   for p in e.student.parameters():p.data.add_(9)
   e.optimizer.param_groups[0]['lr']=.5
   e.successful_updates=999;extra=e.restore(path)
   self.assertEqual(extra,{'source_cursor':3});self.assertEqual(e.successful_updates,1);self.assertTrue(all(torch.equal(v,saved[k]) for k,v in e.teacher.model.state_dict().items()))
   self.assertTrue(all(torch.equal(v,student_saved[k]) for k,v in e.student.state_dict().items()));self.assertEqual(e.optimizer.param_groups[0]['lr'],.01)
   for key,item in e.optimizer.state_dict()['state'].items():
    for name,val in item.items():self.assertTrue(torch.equal(val,opt_saved['state'][key][name]) if torch.is_tensor(val) else val==opt_saved['state'][key][name])
   self.assertEqual(random.getstate(),python_state);self.assertTrue(np.array_equal(np.random.get_state()[1],numpy_state[1]));self.assertTrue(torch.equal(torch.get_rng_state(),torch_state));self.assertFalse(e.teacher.training)
 def test_hash_pinned_d_checkpoint_no_seed_selection(self):
  model=Tiny()
  with tempfile.TemporaryDirectory() as folder:
   p=Path(folder)/'d.pt';torch.save({'model':model.state_dict(),'config':{'unit':'D','model':'synthetic','seed':42}},p);h=hashlib.sha256(p.read_bytes()).hexdigest()
   other=Tiny();record=initialize_student_from_d(other,p,h,'synthetic');self.assertEqual(record['seed'],42);self.assertTrue(all(torch.equal(v,model.state_dict()[k]) for k,v in other.state_dict().items()))
   with self.assertRaisesRegex(ValueError,'SHA256'):initialize_student_from_d(other,p,'0'*64,'synthetic')
   with self.assertRaisesRegex(ValueError,'D model'):initialize_student_from_d(other,p,h,'other')

if __name__=='__main__':unittest.main()
