import unittest
import numpy as np
from src.registration.spatial_candidates import native_affine,native_corners,conservative_gap

class SpatialCandidateTests(unittest.TestCase):
 def test_working_native_conversion_with_origins(self):
  matrix=np.array([[.5,-.01,300],[.01,.5,100]])
  source_origin=np.array([1024,2048]);target_origin=np.array([512,256])
  converted=native_affine(matrix,2,4,source_origin,target_origin)
  point=np.array([1800,2500])
  expected=(matrix@np.r_[(point-source_origin)/2,1])*4+target_origin
  self.assertTrue(np.allclose(converted@np.r_[point,1],expected))
 def test_buffer_boundary_and_explicit_native_coordinates(self):
  corners=native_corners(np.array([[1,0,0],[0,1,0]]),{'grid_row':'0','grid_col':'0'})
  self.assertEqual(conservative_gap(corners,[{'grid_row':'0','grid_col':'4'}]),512)
  self.assertEqual(conservative_gap(corners,[{'grid_row':'0','grid_col':'3'}]),256)
  moved=corners+np.array([1,0])
  self.assertEqual(conservative_gap(moved,[{'grid_row':'0','grid_col':'4'}]),511)
  with self.assertRaises(ValueError):conservative_gap(corners,[])

if __name__=='__main__':unittest.main()
