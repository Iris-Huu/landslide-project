"""SAM target validity is image-only and independent of label-assisted scoring."""
import unittest
from unittest.mock import patch
import numpy as np
from src.data.inference_validity import inference_valid_mask

class TargetValidityTest(unittest.TestCase):
 def test_edge_black_only_without_label_rule(self):
  rgb=np.full((3,5,5),255,dtype=np.uint8)
  rgb[:,0,0]=0;rgb[:,1,0]=0;rgb[:,3,3]=0
  with patch('src.data.nodata_v1.valid_mask_v1',side_effect=AssertionError('label-assisted rule forbidden')):
   valid=inference_valid_mask(rgb)
  self.assertFalse(valid[0,0]);self.assertFalse(valid[1,0]);self.assertTrue(valid[3,3]);self.assertTrue(valid[4,4])
  with self.assertRaises(TypeError):inference_valid_mask(rgb,np.zeros((5,5)))

if __name__=='__main__':unittest.main()
