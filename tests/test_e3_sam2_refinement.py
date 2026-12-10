import unittest
import numpy as np
from src.training.e3_sam2_refinement import components_and_boxes,refine
class TestRefinement(unittest.TestCase):
 def test_empty_boxes_and_no_candidates(self):
  v=np.ones((4,4),bool);p=np.full((4,4),.01)
  def none(box):return np.empty((0,4,4),bool),np.empty((0,),float)
  empty=refine(p,v,none,min_area=1);self.assertEqual(empty['boxes'],0);self.assertTrue(empty['loss_valid'].all())
  p[1,1]=.99;r=refine(p,v,none,min_area=1)
  self.assertEqual(r['records'][0]['status'],'rejected_no_candidates');self.assertFalse(r['loss_valid'][1,1])
 def test_coordinates_accept_reject_and_background_priority(self):
  p=np.full((8,8),.01);v=np.ones((8,8),bool);p[1:3,2:4]=.99;p[5:7,5:7]=.99;v[1,2]=False
  boxes,small,n=components_and_boxes(p,v,2);self.assertEqual(n,2);self.assertEqual(boxes[0]['bbox_xyxy'],[2,1,4,3])
  def pred(box):
   m=np.zeros((8,8),bool)
   if box[0]==2:m[1:3,2:4]=True;m[3,3]=True
   else:m[5,5]=True
   return np.stack([m]),np.array([.8])
  r=refine(p,v,pred,tau=.5,min_area=2);self.assertEqual([x['status'] for x in r['records']],['accepted','rejected_iou'])
  self.assertTrue(r['mask'][3,3]);self.assertTrue(r['loss_valid'][3,3]);self.assertFalse(r['mask'][1,2]);self.assertFalse(r['loss_valid'][1,2]);self.assertFalse(r['loss_valid'][5,5]);self.assertTrue(r['loss_valid'][0,0])
 def test_conflicts_small_and_disabled(self):
  p=np.full((7,7),.01);v=np.ones((7,7),bool);p[1,1:3]=.99;p[5,4:6]=.99;p[3,3]=.99
  def pred(box):
   m=np.zeros_like(v);x,y,x2,y2=box;m[y:y2,x:x2]=True;m[3,2]=True
   return np.stack([m]),np.array([.9])
  r=refine(p,v,pred,tau=.5,min_area=2);self.assertFalse(r['loss_valid'][3,2]);self.assertFalse(r['loss_valid'][3,3]);self.assertGreater(r['conflict_pixels'],0)
  base=refine(p,v,pred,enabled=False);self.assertTrue(base['mask'][3,3]);self.assertTrue(base['loss_valid'][0,0])
if __name__=='__main__':unittest.main()
