"""Optional box-prompted refinement of binary EMA pseudo-labels on original grid."""
import numpy as np
from scipy import ndimage

def components_and_boxes(probability,valid,min_area=64):
 p=np.asarray(probability);v=np.asarray(valid)
 if p.ndim!=2 or p.shape!=v.shape or v.dtype!=np.bool_ or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Expected finite 2-D probability and boolean valid grid')
 if not isinstance(min_area,int) or min_area<1:raise ValueError('min_area must be positive')
 labels,n=ndimage.label((p>=.5)&v,structure=ndimage.generate_binary_structure(2,1));boxes=[];small=np.zeros_like(v)
 for i in range(1,n+1):
  component=labels==i;ys,xs=np.nonzero(component);area=len(xs)
  if area<min_area:small|=component;continue
  # Pixel-edge coordinates, SAM XYXY, max exclusive; no resize in caller.
  boxes.append({'component_id':i,'bbox_xyxy':[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],'teacher_area':area,'mask':component})
 return boxes,small,n

def refine(probability,valid,predict_masks,*,tau=.5,min_area=64,enabled=True):
 """predict_masks(box) returns K boolean masks and K SAM quality scores.

 Teacher components are 4-connected p>=.5. Select SAM candidate by highest
 valid-area IoU to its own teacher component (lowest candidate index on ties).
 Accepted regions are positives; rejected proposals, unmatched teacher pixels,
 small components and all overlapping proposals are ignored. Remaining original
 EMA high-confidence negatives are retained; accepted positives win over negatives.
 """
 p=np.asarray(probability);v=np.asarray(valid);boxes,small,n=components_and_boxes(p,v,min_area)
 if not 0<=tau<=1:raise ValueError('Invalid tau')
 if not enabled:
  pos=v&(p>=.95);neg=v&((np.float32(1)-p)>=np.float32(.95))
  return {'mask':pos,'loss_valid':pos|neg,'accepted':[],'records':[],'teacher_components':n,'boxes':0,'candidate_masks':0,'disabled':True}
 coverage=np.zeros(v.shape,dtype=np.int32);uncertain=small.copy();accepted_masks=[];records=[];candidate_count=0
 for box in boxes:
  masks,scores=predict_masks(box['bbox_xyxy']);masks=np.asarray(masks);scores=np.asarray(scores)
  if masks.ndim!=3 or masks.shape[1:]!=p.shape or len(scores)!=len(masks) or not np.isfinite(scores).all():raise ValueError('SAM output must be K original-grid masks with finite scores')
  candidate_count+=len(masks);teacher=box['mask']
  if not len(masks):
   uncertain|=teacher;coverage+=teacher;records.append({'component_id':box['component_id'],'bbox_xyxy':box['bbox_xyxy'],'teacher_area':box['teacher_area'],'status':'rejected_no_candidates','iou':None,'sam_area':0,'candidate_count':0});continue
  candidates=np.asarray(masks,dtype=bool)&v[None];unions=np.logical_or(candidates,teacher).sum(axis=(1,2));intersections=np.logical_and(candidates,teacher).sum(axis=(1,2));ious=np.divide(intersections,unions,out=np.zeros(len(unions),dtype=float),where=unions!=0)
  best=int(np.argmax(ious));selected=candidates[best];iou=float(ious[best]);accepted=iou>=tau
  support=teacher|selected;coverage+=support
  if accepted:
   accepted_masks.append(selected);uncertain|=teacher&~selected
  else:uncertain|=support
  records.append({'component_id':box['component_id'],'bbox_xyxy':box['bbox_xyxy'],'teacher_area':box['teacher_area'],'status':'accepted' if accepted else 'rejected_iou','iou':iou,'sam_area':int(selected.sum()),'candidate_count':len(masks),'selected_candidate_index':best,'sam_score':float(scores[best])})
 conflict=coverage>1;uncertain|=conflict
 positive=np.logical_or.reduce(accepted_masks) if accepted_masks else np.zeros_like(v)
 positive &=v&~uncertain
 negative=v&((np.float32(1)-p)>=np.float32(.95))&~positive&~uncertain
 return {'mask':positive,'loss_valid':positive|negative,'accepted':[r['component_id'] for r in records if r['status']=='accepted'],'records':records,'teacher_components':n,'boxes':len(boxes),'candidate_masks':candidate_count,'small_pixels':int(small.sum()),'conflict_pixels':int(conflict.sum()),'ignored_pixels':int((v&~(positive|negative)).sum()),'disabled':False}
