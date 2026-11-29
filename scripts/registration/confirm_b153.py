"""Local confirmation of the only separated new B coarse peak; TRAIN RGB only."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np
from scripts.registration.incremental_b_groups import mosaic,gradient,ncc
from src.data_audit.e2_common import read_csv,sha

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 cv2.setNumThreads(2);cv2.setRNGSeed(42)
 previous=ROOT/'data/interim/registration/b_incremental_groups_v1.json';search=json.loads(previous.read_text());coarse=next(x for x in search['searched'] if x['component']=='153')['best']
 satrows=[r for r in read_csv(ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv') if r['component']=='153']
 uavrows=read_csv(ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv');train=[r for r in uavrows if r['split_v1']=='train']
 sat,sm,so=mosaic(satrows,ROOT/'data/raw/CAS/Moxitaidi_SAT/img',4);uav,um,uo=mosaic(train,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m/img',4)
 tx,ty=coarse['translation_native_xy'];lx=max(0,int((tx-uo[1])/4)-32);ly=max(0,int((ty-uo[0])/4)-32);rx=min(uav.shape[1],int((tx-uo[1])/4+sat.shape[1])+32);ry=min(uav.shape[0],int((ty-uo[0])/4+sat.shape[0])+32)
 target=uav[ly:ry,lx:rx];tm=um[ly:ry,lx:rx]
 sift=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.02)
 def features(image,mask):return sift.detectAndCompute(cv2.createCLAHE(2.,(8,8)).apply(image.astype(np.uint8)),cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))*255)
 sk,sd=features(sat,sm);uk,ud=features(target,tm);payload={'component':'153','input_sha256':{str(previous.relative_to(ROOT)):sha(previous)},'source_features':len(sk),'target_features':len(uk),'added_candidates':0,'candidate_approval_unchanged':True}
 matches=[]
 if sd is not None and ud is not None:
  matcher=cv2.BFMatcher();forward={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(sd,ud,k=2) if m.distance<.75*n.distance};back={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(ud,sd,k=2) if m.distance<.75*n.distance};seen_s=set();seen_t=set()
  for i,j in forward.items():
   ss=tuple(round(v,1) for v in sk[i].pt);tt=tuple(round(v,1) for v in uk[j].pt)
   if back.get(j)==i and ss not in seen_s and tt not in seen_t:matches.append((i,j));seen_s.add(ss);seen_t.add(tt)
 payload['unique_mutual_matches']=len(matches)
 if len(matches)>=12:
  s=np.float32([sk[i].pt for i,j in matches]);t=np.float32([uk[j].pt for i,j in matches]);order=np.random.default_rng(42).permutation(len(matches));hold=order[::3];fit=np.setdiff1d(order,hold)
  mat,inside=cv2.estimateAffinePartial2D(s[fit],t[fit],method=cv2.RANSAC,ransacReprojThreshold=2.,maxIters=10000,confidence=.999)
  if mat is not None:
   errors=np.linalg.norm(s@mat[:,:2].T+mat[:,2]-t,axis=1);inliers=inside.ravel().astype(bool);scale=float(np.hypot(mat[0,0],mat[1,0]));span=np.ptp(s[fit][inliers],axis=0).tolist() if inliers.any() else [0,0]
   native_shift=mat[:,2]*4+np.array([uo[1]+lx*4,uo[0]+ly*4]);origin=np.array([so[1],so[0]]);native_mat=np.column_stack([mat[:,:2],native_shift-mat[:,:2]@origin])
   reliable=int(inliers.sum())>=8 and int((errors[hold]<=2).sum())>=4 and np.median(errors[hold])<=2 and min(span)>=64 and .9<=scale<=1.1
   payload.update(matrix_sat_native_to_uav_native=native_mat.tolist(),native_scale=scale,fit_inliers=int(inliers.sum()),holdout_count=len(hold),holdout_supported=int((errors[hold]<=2).sum()),holdout_median_error_native=float(np.median(errors[hold])*4),fit_span_working_xy=span,reliable_local_location=bool(reliable))
   if reliable:
    holdouts=[r for r in uavrows if r['split_v1'] in ('val','test')];tiles=[]
    for r in satrows:
     x=int(r['grid_col'])*256;y=int(r['grid_row'])*256;corners=np.array([[x,y,1],[x+512,y,1],[x+512,y+512,1],[x,y+512,1]])@native_mat.T;lo=corners.min(axis=0);hi=corners.max(axis=0)
     gap=min(max(int(h['grid_col'])*256-hi[0],lo[0]-(int(h['grid_col'])*256+512),int(h['grid_row'])*256-hi[1],lo[1]-(int(h['grid_row'])*256+512),0) for h in holdouts)
     tiles.append({'filename':r['filename'],'component':'153','holdout_bbox_gap_pixels':float(gap),'passes_buffer512_plus128':bool(gap>=640),'approved_for_training':False})
    payload['tiles']=tiles;payload['added_candidates']=sum(t['passes_buffer512_plus128'] for t in tiles)
 payload['status']='reliable_location_geometry_screened' if payload.get('reliable_local_location') else 'no_reliable_local_confirmation_not_admitted'
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload,indent=2))
if __name__=='__main__':main()
