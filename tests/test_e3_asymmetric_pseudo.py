import unittest
import torch
from src.training.e3_asymmetric_pseudo import asymmetric_pseudo_labels
from src.training.e3_ema_self_training import pseudo_labels
class TestThreshold(unittest.TestCase):
 def test_sets(self):
  p=torch.tensor([[[[.01,.04,.06,.49,.5,.89,.91,.96,.99]]]])
  valid=torch.tensor([[[[1,1,1,1,1,1,1,1,0]]]],dtype=torch.bool)
  logits=torch.logit(p);oldlabel,oldkeep,_=pseudo_labels(logits,valid,.95);label,keep,stats=asymmetric_pseudo_labels(logits,valid)
  oldpos=oldkeep&oldlabel.bool();oldneg=oldkeep&~oldlabel.bool();newpos=keep&label.bool();newneg=keep&~label.bool()
  self.assertFalse(bool((oldpos&~newpos).any()));self.assertTrue(torch.equal(oldneg,newneg));self.assertFalse(bool((newpos&newneg).any()));self.assertFalse(bool((keep&~valid).any()))
  self.assertEqual(stats['retained_positive'],2);self.assertEqual(stats['retained_negative'],2)
if __name__=='__main__':unittest.main()
