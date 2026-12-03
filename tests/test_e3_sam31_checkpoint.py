import unittest
import torch
from torch import nn
from src.training.e3_sam31_checkpoint import complete_rope_state
class TestComplete(unittest.TestCase):
 def test_no_unexpected_or_learned_missing(self):
  class M(nn.Module):
   def __init__(self):
    super().__init__();self.detector=nn.Module();self.detector.backbone=nn.Module();self.detector.backbone.vision_backbone=nn.Module();self.detector.backbone.vision_backbone.trunk=nn.Module();self.detector.backbone.vision_backbone.trunk.blocks=nn.ModuleList([nn.Module()]);a=nn.Module();self.detector.backbone.vision_backbone.trunk.blocks[0].attn=a;c=torch.tensor([complex(1,2),complex(3,4)]);a.register_buffer('freqs_cis',c);a.register_buffer('freqs_cis_real',c.real.clone());a.register_buffer('freqs_cis_imag',c.imag.clone());a.weight=nn.Parameter(torch.ones(1))
  m=M();allstate=m.state_dict();state={k:v for k,v in allstate.items() if not k.endswith(('_real','_imag'))};done,rec=complete_rope_state(m,state,2);self.assertEqual(len(rec),2);m.load_state_dict(done,strict=True)
  bad={k:v for k,v in state.items() if not k.endswith('weight')}
  with self.assertRaises(ValueError):complete_rope_state(m,bad,3)
  with self.assertRaises(ValueError):complete_rope_state(m,dict(state,unexpected=torch.ones(1)),2)
if __name__=='__main__':unittest.main()
