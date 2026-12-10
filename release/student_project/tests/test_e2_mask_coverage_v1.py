import unittest
import numpy as np
from scripts.audit.e2_mask_and_valid_coverage_v1 import overlap

class MaskOverlapTest(unittest.TestCase):
    def test_horizontal_and_diagonal_single_channel(self):
        a=np.arange(512*512).reshape(512,512)
        b=np.zeros_like(a); b[:,:256]=a[:,256:]
        x,y=overlap(a,b,0,1)
        self.assertEqual(x.shape,(512,256)); self.assertTrue(np.array_equal(x,y))
        b[:256,:256]=a[256:,256:]
        x,y=overlap(a,b,1,1)
        self.assertEqual(x.shape,(256,256)); self.assertTrue(np.array_equal(x,y))
    def test_negative_column(self):
        a=np.arange(512*512).reshape(512,512); b=np.zeros_like(a)
        b[:256,256:]=a[256:,:256]
        x,y=overlap(a,b,1,-1); self.assertTrue(np.array_equal(x,y))

if __name__=='__main__': unittest.main()
