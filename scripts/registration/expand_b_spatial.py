"""Group-level satellite bridges and expanded UAV geometric references; no labels."""
import argparse,csv,json,sys,math,warnings
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,rasterio
from scipy.spatial import ConvexHull
from src.data_audit.e2_common import read_csv,sha
from src.registration.spatial_candidates import native_affine
from scripts.registration.incremental_b_groups import mosaic
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)

FACTOR=2

def features(image,coverage):
 # Reject filling and flat support; this is registration support, not label validity.
 gray=np.clip(image,0,255).astype(np.uint8)
 mask=cv2.erode(coverage.astype(np.uint8),np.ones((9,9),np.uint8))
 mean=cv2.boxFilter(image,-1,(9,9));var=cv2.boxFilter(image*image,-1,(9,9))-mean*mean
 mask[(var<16)|(gray<3)|(gray>252)]=0
 enhanced=cv2.createCLAHE(2.,(16,16)).apply(gray)
 kp,desc=cv2.SIFT_create(nfeatures=40000,contrastThreshold=.02).detectAndCompute(enhanced,mask*255)
 points=np.float32([k.pt for k in kp]).reshape(-1,2)
 return points,desc,mask

def mutual(source,target):
 if source is None or target is None or min(len(source),len(target))<2:return []
 matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=128))
 def ratios(a,b):return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(a,b,k=2) if m.distance<.75*n.distance}
 f=ratios(source,target);b=ratios(target,source)
 return [(i,j) for i,j in f.items() if b.get(j)==i]

def assess(src,dst,mode):
 sp,sd,sm=src['features'];tp,td,tm=dst['features'];pairs=mutual(sd,td);unique=[];ss=set();ts=set()
 for i,j in pairs:
  a=tuple(np.round(sp[i],1));b=tuple(np.round(tp[j],1))
  if a not in ss and b not in ts:unique.append((i,j));ss.add(a);ts.add(b)
 result={'source':src['name'],'target':dst['name'],'unique_matches':len(unique),'status':'insufficient_matches'}
 if len(unique)<12:return result
 s=np.float32([sp[i] for i,j in unique]);t=np.float32([tp[j] for i,j in unique]);order=np.random.default_rng(42).permutation(len(s));hold=order[::3];fit=np.setdiff1d(order,hold)
 matrix,mask=cv2.estimateAffinePartial2D(s[fit],t[fit],method=cv2.RANSAC,ransacReprojThreshold=2.5,maxIters=20000,confidence=.999,refineIters=10)
 if matrix is None:return dict(result,status='no_transform')
 error=np.linalg.norm(s@matrix[:,:2].T+matrix[:,2]-t,axis=1);inside=mask.ravel().astype(bool);scale=float(np.hypot(matrix[0,0],matrix[1,0]));native_scale=scale*dst.get('factor',FACTOR)/src.get('factor',FACTOR);rotation=math.degrees(math.atan2(matrix[1,0],matrix[0,0]));good_hold=hold[error[hold]<=2.5];good_fit=fit[inside];good=np.concatenate([good_fit,good_hold]);span=np.ptp(s[good],axis=0) if len(good) else np.zeros(2)
 result.update(scale=scale,rotation_degrees=rotation,fit_inliers=len(good_fit),holdout_total=len(hold),holdout_inliers=len(good_hold),holdout_median_error_working=float(np.median(error[hold])),support_span_working_xy=span.tolist(),matrix_working=matrix.tolist())
 scale_ok=(.4<=native_scale<=2.2) if mode=='sat_bridge' else (.8<=native_scale<=1.2 or 1.7<=native_scale<=2.3)
 fit_ok=len(good_fit)>=8 and len(good_hold)>=4 and len(good_hold)/len(hold)>=.5 and np.median(error[hold])<=2.5 and min(span)>=64 and abs(rotation)<=5 and scale_ok
 if not fit_ok:return dict(result,status='geometric_support_failed')
 # Independent raster windows, without using matched feature points as scores.
 size=(dst['gray'].shape[1],dst['gray'].shape[0]);warped=cv2.warpAffine(src['gray'],matrix,size,flags=cv2.INTER_LINEAR)
 wc=cv2.warpAffine(src['coverage'].astype(np.uint8),matrix,size,flags=cv2.INTER_NEAREST)>0
 overlap=wc&dst['coverage'];checks=[];centers=[]
 for y in range(64,size[1]-63,128):
  for x in range(64,size[0]-63,128):
   sl=np.s_[y-64:y+64,x-64:x+64];v=overlap[sl]
   if v.mean()<.8:continue
   aa=warped[sl][v];bb=dst['gray'][sl][v]
   if min(aa.std(),bb.std())<8:continue
   corr=float(np.corrcoef(aa,bb)[0,1]);checks.append({'center_target_working_xy':[x,y],'support_pixels':int(v.sum()),'gray_ncc':corr})
 checks=sorted(checks,key=lambda x:x['gray_ncc'],reverse=True)
 selected=[]
 for check in checks:
  c=np.array(check['center_target_working_xy'])
  if all(np.linalg.norm(c-np.array(z['center_target_working_xy']))>=128 for z in selected):selected.append(check)
  if len(selected)>=6:break
 good_windows=[c for c in selected if c['gray_ncc']>=(.8 if mode=='sat_bridge' else .45)]
 # Need two spatially separate image-support checks; no flat/black/white bridges.
 result.update(independent_windows=selected,good_independent_windows=len(good_windows),overlap_working_pixels=int(overlap.sum()),source_coverage_fraction=float(overlap.sum()/max(1,src['coverage'].sum()*scale**2)))
 if len(good_windows)<2:return dict(result,status='independent_raster_support_failed')
 origin_s=np.array([src['origin'][1],src['origin'][0]],float);origin_t=np.array([dst['origin'][1],dst['origin'][0]],float)
 native=native_affine(matrix,src.get('factor',FACTOR),dst.get('factor',FACTOR),origin_s,origin_t)
 result.update(status='supported_group_relation',native_scale=native_scale,source_factor=src.get('factor',FACTOR),target_factor=dst.get('factor',FACTOR),matrix_native=native.tolist(),source_supported_points_native=(s[good]*src.get('factor',FACTOR)+origin_s).tolist(),target_supported_points_native=(t[good]*dst.get('factor',FACTOR)+origin_t).tolist())
 return result

def load_group(platform,component,rows,cache):
 key=(platform,component)
 if key in cache:return cache[key]
 directory=ROOT/'data/raw/CAS'/('Moxitaidi_SAT' if platform=='sat' else 'Moxitaidi_UAV_0.6m')/'img'
 selected=[r for r in rows if r['component']==component];gray,coverage,origin=mosaic(selected,directory,FACTOR)
 item={'name':platform+'_'+component,'gray':gray,'coverage':coverage,'origin':origin,'rows':selected};item['features']=features(gray,coverage);cache[key]=item
 print('loaded',item['name'],len(selected),gray.shape,'features',len(item['features'][0]),flush=True)
 return item

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(exist_ok=False,parents=True)
 cv2.setNumThreads(2);cv2.setRNGSeed(42)
 satpath=ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv';upath=ROOT/'data/interim/reconstructed_grids/uav_grid_coordinates_v2.csv';sat=read_csv(satpath);uav=read_csv(upath);sizes=Counter(r['component'] for r in sat);cache={};records=[]
 old=ROOT/'data/interim/registration/mosaic_similarity_diagnostic_v1.json';diag=json.loads(old.read_text());located={}
 # Original SAT and UAV working factors differ (2 vs 4).
 for comp in ['154','158']:
  e=next(x for x in diag['results'] if x['name']=='satellite_component_'+comp);mat=np.array(e['matrix_sat_working_to_uav_working']);located[comp]=np.column_stack([mat[:,:2]*2,mat[:,2]*4])
 queries=[k for k,n in sizes.most_common() if n>=3 and k not in {'154','158'}]
 record={'status':'started','factor':FACTOR,'scope':'RGB-only group bridges and expanded UAV reference; no masks/model outputs','criteria':'>=8 fit inliers, >=4 and >=50% held-out support within 2.5 working px, bounded scale/rotation, >=2 separated nonflat raster windows','input_sha256':{str(satpath.relative_to(ROOT)):sha(satpath),str(upath.relative_to(ROOT)):sha(upath)},'relations':records,'located_native_transforms':{},'expanded_uav_relations':[]}
 def save():
  record['located_native_transforms']={k:v.tolist() for k,v in located.items()};(a.output_dir/'search.json').write_text(json.dumps(record,indent=2)+'\n')
 anchors=[load_group('sat',k,sat,cache) for k in ['154','158']]
 for group in queries:
  src=load_group('sat',group,sat,cache)
  for target in anchors:
   res=assess(src,target,'sat_bridge');records.append(res);print(src['name'],'->',target['name'],res['status'],res.get('fit_inliers'),res.get('good_independent_windows'),flush=True)
   if res['status']=='supported_group_relation':
    mat=np.vstack([np.array(res['matrix_native']),[0,0,1]]);located[group]=(np.vstack([located[target['name'].split('_')[1]],[0,0,1]])@mat)[:2];res['propagation_chain']=[src['name'],target['name'],'uav_2'];res['error_sources']=['source-to-anchor local geometric/raster uncertainty','anchor-to-UAV transform and extrapolation uncertainty'];break
  save()
 # Expanded reference: full group 2 (including holdout RGB for geometry only),
 # plus all excluded UAV groups. Coordinates/split roles are never modified.
 references=[load_group('uav',k,uav,cache) for k in ['2','1','3','6','5','8','4','7']]
 for reference in references[1:]:
  res=assess(reference,references[0],'sat_bridge');record['expanded_uav_relations'].append(res);save()
 for group in queries:
  if group in located:continue
  src=load_group('sat',group,sat,cache)
  for target in references:
   res=assess(src,target,'uav_location');records.append(res);print(src['name'],'->',target['name'],res['status'],res.get('fit_inliers'),res.get('good_independent_windows'),flush=True)
   if res['status']=='supported_group_relation':
    if target['name']=='uav_2':located[group]=np.array(res['matrix_native']);res['propagation_chain']=[src['name'],'uav_2'];break
    relation=next((r for r in record['expanded_uav_relations'] if r['source']==target['name'] and r['status']=='supported_group_relation'),None)
    if relation:
     located[group]=(np.vstack([relation['matrix_native'],[0,0,1]])@np.vstack([res['matrix_native'],[0,0,1]]))[:2];res['propagation_chain']=[src['name'],target['name'],'uav_2'];break
    res['isolation_status']='Unconnected UAV reference; not admitted'
  save()
 record['status']='search_completed';save()

if __name__=='__main__':main()
