import unittest
import numpy as np
from src.training.e3_sam31_box_adapter import Sam31BoxAdapter
from src.training.e3_sam2_refinement import refine
class FakePredictor:
 def __init__(self):self.calls=[]
 def handle_request(self,r):
  self.calls.append(r)
  if r['type']=='start_session':return {'session_id':'s'}
  if r['type']=='add_prompt':
   masks=np.zeros((2,512,512),dtype=bool);masks[0,20:30,10:20]=True;masks[1,22:28,12:18]=True
   return {'outputs':{'out_binary_masks':masks,'out_probs':np.array([.7,.8])}}
  return {}
class TestAdapter(unittest.TestCase):
 def test_xywh_masks_and_unchanged_selector(self):
  f=FakePredictor();a=Sam31BoxAdapter(f,np.zeros((512,512,3),np.uint8));p=np.full((512,512),.01);p[20:30,10:20]=.99
  r=refine(p,np.ones_like(p,dtype=bool),a,tau=.5,min_area=64)
  self.assertEqual(f.calls[1]['bounding_boxes'],[[10/512,20/512,10/512,10/512]])
  self.assertEqual(r['records'][0]['selected_candidate_index'],0);self.assertEqual(r['records'][0]['iou'],1.0);self.assertEqual(r['candidate_masks'],2);a.close();self.assertEqual(f.calls[-1]['type'],'close_session')
if __name__=='__main__':unittest.main()
