"""SAM 3.1 multiplex predictor bridge to the existing Class-IoU refinement callback.

The official box API exposes a variable number of instance masks, rather than
SAM 2.1's three multimask alternatives. All returned masks are handed to the
unchanged teacher-IoU selector; no candidate is fabricated or preselected here.
"""
import numpy as np
from PIL import Image

class Sam31BoxAdapter:
 def __init__(self,predictor,rgb):
  a=np.asarray(rgb)
  if a.dtype!=np.uint8 or a.shape!=(512,512,3):raise ValueError('Expected original 512x512 RGB uint8')
  self.predictor=predictor
  session=predictor.handle_request({'type':'start_session','resource_path':[Image.fromarray(a,'RGB')]})
  self.session=session['session_id']
 def __call__(self,box):
  if len(box)!=4 or any(not isinstance(v,(int,np.integer)) for v in box):raise ValueError('Expected integer xyxy box')
  x1,y1,x2,y2=map(int,box)
  if not(0<=x1<x2<=512 and 0<=y1<y2<=512):raise ValueError('Box outside 512 grid')
  response=self.predictor.handle_request({'type':'add_prompt','session_id':self.session,'frame_index':0,'bounding_boxes':[[x1/512,y1/512,(x2-x1)/512,(y2-y1)/512]],'bounding_box_labels':[1],'clear_old_boxes':True})
  outputs=response['outputs'];masks=np.asarray(outputs['out_binary_masks']);scores=np.asarray(outputs['out_probs'])
  if masks.ndim!=3 or masks.shape[1:]!=(512,512) or scores.shape!=(len(masks),) or not np.isfinite(scores).all():raise ValueError('Unexpected SAM 3.1 original-grid output')
  return masks.astype(bool),scores
 def close(self):
  self.predictor.handle_request({'type':'close_session','session_id':self.session})
