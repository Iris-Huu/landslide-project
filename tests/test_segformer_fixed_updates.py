import random,unittest
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from src.models.segformer import build_segformer
from src.training.fixed_updates import evaluate_segformer_development,next_batch_indices

class SegformerValidationSafetyTest(unittest.TestCase):
 def test_validation_restores_mode_rng_buffers_and_cursor(self):
  torch.set_num_threads(2);random.seed(17);np.random.seed(17);torch.manual_seed(17)
  model,_=build_segformer('mit_b2');model.train()
  x=torch.rand(2,3,64,64);y=torch.randint(0,2,(2,1,64,64)).float();v=torch.ones_like(y,dtype=torch.bool)
  loader=DataLoader(TensorDataset(x,y,v),batch_size=1,shuffle=False,generator=torch.Generator().manual_seed(17))
  before={k:t.clone() for k,t in model.state_dict().items()};cursor=(2,31);batch=next_batch_indices(237,17,*cursor,8)
  cfg={'dice_smooth':1.,'bce_weight':1.,'dice_weight':1.}
  result,safety=evaluate_segformer_development(model,loader,'cpu',cfg,cursor)
  self.assertTrue(all(safety.values()));self.assertTrue(model.training);self.assertEqual(cursor,(2,31));self.assertEqual(batch,next_batch_indices(237,17,*cursor,8))
  self.assertTrue(all(torch.equal(t,before[k]) for k,t in model.state_dict().items()));self.assertTrue(np.isfinite(result['loss']))

if __name__=='__main__':unittest.main()
