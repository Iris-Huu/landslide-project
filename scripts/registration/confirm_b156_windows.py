"""Check a new partial-overlap location using separated gradient windows."""
import json,sys,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,rasterio
from scripts.registration.incremental_b_groups import mosaic,gradient
from src.data_audit.e2_common import read_csv,sha
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)

def local_ncc(search,search_mask,template,template_mask):
 corr=lambda x,y:cv2.matchTemplate(np.ascontiguousarray(x,np.float32),np.ascontiguousarray(y,np.float32),cv2.TM_CCORR)
 ma=template_mask.astype(np.float32);mb=search_mask.astype(np.float32);a=template*ma;b=search*mb
 n=np.maximum(corr(mb,ma),0);safe=np.maximum(n,1);sa=corr(mb,a);sb=corr(b,ma);aa=corr(mb,template*a);bb=corr(search*b,ma);ab=corr(b,a)
 den=np.sqrt(np.maximum(aa-sa*sa/safe,0)*np.maximum(bb-sb*sb/safe,0));score=np.full(n.shape,-np.inf,np.float32);ok=(n>=.8*ma.sum())&(den>1e-5);np.divide(ab-sa*sb/safe,den,out=score,where=ok);return score

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 cv2.setNumThreads(2)
 previous=ROOT/'data/interim/registration/b_partial_search_v1/search.json';data=json.loads(previous.read_text());group=next(g for g in data['groups'] if g['component']=='156');old=group['local_confirmations'][0];candidate=np.array(old['coarse_hypothesis']['matrix_sat_native_to_uav_native'])
 sr=[r for r in read_csv(ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv') if r['component']=='156'];ur=[r for r in read_csv(ROOT/'data/interim/reconstructed_grids/uav_grid_coordinates_v2.csv') if r['component']=='2']
 source,sm,so=mosaic(sr,ROOT/'data/raw/CAS/Moxitaidi_SAT/img',2);reference,rm,uo=mosaic(ur,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m/img',4)
 corners=np.array([[so[1],so[0],1],[so[1]+source.shape[1]*2,so[0],1],[so[1]+source.shape[1]*2,so[0]+source.shape[0]*2,1],[so[1],so[0]+source.shape[0]*2,1]])@candidate.T
 lo=np.maximum(np.floor((corners.min(axis=0)-np.array([uo[1],uo[0]]))/4-32).astype(int),0)
 work=np.array(old['matrix_working']);native=np.column_stack([work[:,:2],work[:,2]*2+np.array([uo[1]+lo[0]*4,uo[0]+lo[1]*4])-work[:,:2]@np.array([so[1],so[0]])])
 warp=np.column_stack([native[:,:2]*.5,(native[:,:2]@np.array([so[1],so[0]])+native[:,2]-np.array([uo[1],uo[0]]))/4])
 shape=(reference.shape[1],reference.shape[0]);aligned=cv2.warpAffine(source,warp,shape);am=cv2.warpAffine(sm.astype(np.uint8),warp,shape,flags=cv2.INTER_NEAREST)>0
 ga,am=gradient(aligned,am);gr,rm=gradient(reference,rm);rm=rm>0;am=cv2.erode(am.astype(np.uint8),np.ones((7,7),np.uint8))>0
 radius=12;checks=[]
 for y in range(80,shape[1]-80,64):
  for x in range(80,shape[0]-80,64):
   sl=np.s_[y-64:y+64,x-64:x+64]
   if (am[sl]&rm[sl]).mean()<.8 or min(aligned[sl].std(),reference[sl].std())<8:continue
   search=np.s_[y-64-radius:y+64+radius,x-64-radius:x+64+radius];scores=local_ncc(gr[search],rm[search],ga[sl],am[sl])
   if not np.isfinite(scores).any():continue
   py,px=np.unravel_index(np.argmax(scores),scores.shape);peak=float(scores[py,px]);alt=scores.copy();alt[max(0,py-4):py+5,max(0,px-4):px+5]=-np.inf;second=float(alt.max()) if np.isfinite(alt).any() else None
   checks.append({'center_uav_native_xy':[int(uo[1]+x*4),int(uo[0]+y*4)],'gradient_ncc':peak,'zero_shift_ncc':float(scores[radius,radius]),'second_peak':second,'shift_native_xy':[int((px-radius)*4),int((py-radius)*4)],'at_search_boundary':bool(abs(px-radius)==radius or abs(py-radius)==radius)})
 good=[c for c in checks if c['gradient_ncc']>=.45 and c['zero_shift_ncc']>=.3 and not c['at_search_boundary'] and (c['second_peak'] is None or c['gradient_ncc']-c['second_peak']>=.03)]
 selected=[]
 for c in sorted(good,key=lambda r:r['gradient_ncc'],reverse=True):
  if all(np.linalg.norm(np.array(c['center_uav_native_xy'])-np.array(s['center_uav_native_xy']))>=512 for s in selected):selected.append(c)
 shifts=np.array([r['shift_native_xy'] for r in selected]);median=np.median(shifts,axis=0) if len(shifts) else np.zeros(2);consistent=[r for r in selected if np.linalg.norm(np.array(r['shift_native_xy'])-median)<=16];span=np.ptp(np.array([c['center_uav_native_xy'] for c in consistent]),axis=0) if len(consistent)>1 else [0,0]
 reliable=len(consistent)>=3 and min(span)>=512 and old['fit_inliers']>=8 and old['holdout_inliers']>=4
 payload={'component':'156','input_sha256':{str(previous.relative_to(ROOT)):sha(previous)},'initial_feature_evidence':{k:old[k] for k in ['fit_inliers','holdout_inliers','holdout_total','holdout_median_error_working']},'purpose':'Geometry at 512px-buffer scale; independent windows supplement feature outliers, not pixel-perfect registration.','matrix_sat_native_to_uav_native':native.tolist(),'all_windows':checks,'independent_good_windows':consistent,'median_shift_native_xy':median.tolist(),'support_span_native_xy':list(map(float,span)),'reliable_local_location':bool(reliable),'approval_changed':False}
 if reliable:
  # Apply the independently consistent residual translation and screen full group.
  native[:,2]+=median;payload['matrix_sat_native_to_uav_native']=native.tolist();holds=[r for r in read_csv(ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv') if r['split_v1'] in ('val','test')];tiles=[]
  centers=np.float32([c['center_uav_native_xy'] for c in consistent]);hull=cv2.convexHull(centers)
  for r in sr:
   x=int(r['grid_col'])*256;y=int(r['grid_row'])*256;corners=np.array([[x,y,1],[x+512,y,1],[x+512,y+512,1],[x,y+512,1]])@native.T;lo=corners.min(axis=0);hi=corners.max(axis=0);center=corners.mean(axis=0);supported=cv2.pointPolygonTest(hull,(float(center[0]),float(center[1])),True)>=-512
   gap=min(max(int(h['grid_col'])*256-hi[0],lo[0]-(int(h['grid_col'])*256+512),int(h['grid_row'])*256-hi[1],lo[1]-(int(h['grid_row'])*256+512),0) for h in holds)
   tiles.append({'filename':r['filename'],'component':'156','local_support':bool(supported),'min_holdout_bbox_gap_pixels':float(gap),'passes_by_extra_pixels':{str(m):bool(supported and gap>=512+m) for m in [0,32,64,128]},'approved_for_training':False})
  payload['tiles']=tiles;payload['candidate_counts_by_extra_pixels']={str(m):sum(t['passes_by_extra_pixels'][str(m)] for t in tiles) for m in [0,32,64,128]}
  preview=ROOT/'data/interim/image_previews/b156_window_checks_v1.png';panels=[]
  for c in consistent[:4]:
   x=round((c['center_uav_native_xy'][0]-uo[1])/4);y=round((c['center_uav_native_xy'][1]-uo[0])/4);sl=np.s_[y-64:y+64,x-64:x+64];r=np.clip(aligned[sl],0,255).astype(np.uint8);g=np.clip(reference[sl],0,255).astype(np.uint8);panels.append(np.stack([r,g,g],axis=-1))
  preview.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(preview),cv2.cvtColor(np.concatenate(panels,axis=1),cv2.COLOR_RGB2BGR));payload['overlay']=str(preview.relative_to(ROOT))
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(payload,indent=2)+'\n');print('windows',len(checks),'consistent',len(consistent),'reliable',reliable,'counts',payload.get('candidate_counts_by_extra_pixels'))
if __name__=='__main__':main()
