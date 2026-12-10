import unittest
import numpy as np
from src.data.degradation import degrade_to_gsd

class DegradationBoundaryTests(unittest.TestCase):
 def test_nodata_black_does_not_darken_valid_constant(self):
  valid=np.ones((64,64),bool);valid[:,:24]=False
  image=np.full((3,64,64),180,np.uint8);image[:,~valid]=0
  label=np.zeros((64,64),np.uint8);label[20:40,30:50]=1
  for target in [.5,1.,2.,4.]:
   with self.subTest(target=target):
    out,y,v,meta=degrade_to_gsd(image,label,valid,.2,target)
    self.assertTrue(np.array_equal(v,valid));self.assertTrue(np.array_equal(y,label))
    self.assertTrue(np.all(out[:,valid]==180));self.assertTrue(np.all(out[:,~valid]==0))
    self.assertEqual(meta['requested_factor'],target/.2)
    self.assertAlmostEqual(meta['actual_factor_yx'][0],64/meta['reduced_shape_hw'][0])
 def test_antialias_reduces_high_frequency_without_new_label_values(self):
  y,x=np.indices((64,64));checker=((x+y)%2*255).astype(np.uint8)
  image=np.stack([checker]*3);label=(x>=32).astype(np.uint8);valid=np.ones((64,64),bool)
  out,truth,mask,meta=degrade_to_gsd(image,label,valid,.2,1.)
  self.assertLess(float(out.var()),float(image.var())*.05)
  self.assertTrue(np.array_equal(truth,label));self.assertEqual(set(np.unique(truth)),{0,1})
  with self.assertRaises(ValueError):degrade_to_gsd(image,label,valid,.2,.1)

 def test_training_reader_preserves_stored_original_validity(self):
  import tempfile
  from pathlib import Path
  from src.metrics.checkpoint_evaluation import read_tile
  from src.data_audit.e2_common import sha
  with tempfile.TemporaryDirectory() as folder:
   path=Path(folder)/'version.npz';image=np.full((3,16,16),100,np.uint8);label=np.zeros((16,16),np.uint8);valid=np.ones((16,16),bool);valid[:,0]=False
   np.savez(path,image=image,label=label,valid=valid)
   row={'format':'npz','tile_path':path.name,'tile_sha256':sha(path)}
   _,_,loaded=read_tile(row,Path(folder),16)
   self.assertTrue(np.array_equal(loaded,valid))

if __name__=='__main__':unittest.main()
