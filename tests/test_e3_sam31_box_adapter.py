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
 def test_multiple_boxes_and_images_keep_sessions_and_candidates_separate(self):
  class SessionPredictor:
   def __init__(self):self.next_id=0;self.live=set();self.requests=[]
   def handle_request(self,r):
    self.requests.append(r)
    if r['type']=='start_session':
     self.next_id+=1;sid=str(self.next_id);self.live.add(sid);return {'session_id':sid}
    if r['type']=='close_session':self.live.remove(r['session_id']);return {}
    self.assert_request(r)
    x,y,w,h=r['bounding_boxes'][0];x,y,w,h=(round(v*512) for v in (x,y,w,h));m=np.zeros((1,512,512),dtype=bool);m[0,y:y+h,x:x+w]=True
    return {'outputs':{'out_binary_masks':m,'out_probs':np.array([.8])}}
   def assert_request(self,r):
    if r['session_id'] not in self.live or r['clear_old_boxes'] is not True:raise AssertionError('stale session or prompt')
  f=SessionPredictor();v=np.ones((512,512),bool);p=np.full((512,512),.01);p[10:18,20:28]=.99;p[400:408,504:512]=.99
  a=Sam31BoxAdapter(f,np.zeros((512,512,3),np.uint8));r=refine(p,v,a,tau=.5,min_area=64);a.close()
  self.assertEqual([x['status'] for x in r['records']],['accepted','accepted']);self.assertEqual([x['iou'] for x in r['records']],[1.,1.]);self.assertEqual(r['conflict_pixels'],0)
  requests=[x for x in f.requests if x['type']=='add_prompt'];self.assertEqual([x['session_id'] for x in requests],['1','1']);self.assertEqual(requests[1]['bounding_boxes'],[[504/512,400/512,8/512,8/512]])
  b=Sam31BoxAdapter(f,np.ones((512,512,3),np.uint8));b([0,0,8,8]);b.close();self.assertEqual(f.requests[-2]['session_id'],'2');self.assertEqual(f.live,set())
 def test_duplicate_selected_candidate_is_ignored_as_conflict(self):
  p=np.full((512,512),.01);v=np.ones_like(p,dtype=bool);p[10:18,10:18]=.99;p[20:28,20:28]=.99
  shared=p>=.5
  def duplicate(_):return np.stack([shared]),np.array([.9])
  r=refine(p,v,duplicate,tau=.5,min_area=64)
  self.assertEqual([x['status'] for x in r['records']],['accepted','accepted']);self.assertEqual(r['conflict_pixels'],128)
  self.assertFalse(r['mask'][shared].any());self.assertFalse(r['loss_valid'][shared].any())
if __name__=='__main__':unittest.main()
