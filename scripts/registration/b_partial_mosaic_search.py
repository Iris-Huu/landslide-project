"""Finite partial-support gradient search, then independent local feature/raster confirmation."""
import argparse,json,sys,math,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,rasterio
from scripts.registration.incremental_b_groups import mosaic,gradient,ncc
from scripts.registration.expand_b_spatial import features,assess
from src.data_audit.e2_common import read_csv,sha
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--source-platform',choices=['sat','uav'],default='sat');p.add_argument('--components',nargs='+',default=['148','157','156','153','161','160']);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 cv2.setNumThreads(2);cv2.setRNGSeed(42)
 sat=read_csv(ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv');uav=read_csv(ROOT/'data/interim/reconstructed_grids/uav_grid_coordinates_v2.csv');full=[r for r in uav if r['component']=='2']
 reference,reference_mask,origin=mosaic(full,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m/img',4)
 coarse=cv2.resize(reference,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA);cm=cv2.resize(reference_mask.astype(np.float32),(coarse.shape[1],coarse.shape[0]),interpolation=cv2.INTER_AREA)>.999;cg,cm=gradient(coarse,cm)
 result={'status':'started','reference':'full UAV component2 RGB, no labels','native_reference_pixel_per_coarse_pixel':16,'native_scales':[.95,1,1.05,1.9,2,2.1],'rotations_degrees':[-.5,0,.5],'minimum_source_support_fraction':.25,'scope':'Partial overlap correction to earlier TRAIN-only 80% overlap search; no model outputs','groups':[]}
 def save():(a.output_dir/'search.json').write_text(json.dumps(result,indent=2)+'\n')
 for component in a.components:
  source_rows=sat if a.source_platform=='sat' else uav
  folder='Moxitaidi_SAT' if a.source_platform=='sat' else 'Moxitaidi_UAV_0.6m'
  sr=[r for r in source_rows if r['component']==component];source,source_mask,so=mosaic(sr,ROOT/'data/raw/CAS'/folder/'img',2);trials=[]
  for scale in result['native_scales']:
   shape=(max(4,round(source.shape[1]*scale/8)),max(4,round(source.shape[0]*scale/8)));small=cv2.resize(source,shape,interpolation=cv2.INTER_AREA);sm=cv2.resize(source_mask.astype(np.float32),shape,interpolation=cv2.INTER_AREA)>.999
   for angle in result['rotations_degrees']:
    rot=cv2.getRotationMatrix2D((shape[0]/2,shape[1]/2),angle,1.);b=cv2.warpAffine(small,rot,shape,flags=cv2.INTER_LINEAR);bm=cv2.warpAffine(sm.astype(np.uint8),rot,shape,flags=cv2.INTER_NEAREST)>0;bg,bm=gradient(b,bm)
    if bm.sum()<128:continue
    scores=ncc(cg,cm,bg,bm,minimum_overlap=.25)
    if not np.isfinite(scores).any():continue
    y,x=np.unravel_index(np.argmax(scores),scores.shape);peak=float(scores[y,x]);other=scores.copy();other[max(0,y-4):y+5,max(0,x-4):x+5]=-np.inf;second=float(other.max()) if np.isfinite(other).any() else None
    shift=np.array([int(x)-shape[0]+1,int(y)-shape[1]+1]);aa=rot[:,:2]@np.diag([shape[0]/source.shape[1],shape[1]/source.shape[0]])*8
    bb=(rot[:,2]+shift)*16+np.array([origin[1],origin[0]])-aa@np.array([so[1],so[0]])
    native=np.column_stack([aa,bb]);trials.append({'scale_hypothesis':scale,'rotation':angle,'peak':peak,'second_peak':second,'matrix_source_native_to_uav_native':native.tolist()})
  trials.sort(key=lambda t:t['peak'],reverse=True);selected=[]
  for trial in trials:
   mat=np.array(trial['matrix_source_native_to_uav_native']);center=np.array([so[1]+source.shape[1],so[0]+source.shape[0],1]);pos=mat@center
   if all(np.linalg.norm(pos-np.array(t['matrix_source_native_to_uav_native'])@center)>256 or abs(trial['scale_hypothesis']-t['scale_hypothesis'])>.5 for t in selected):selected.append(trial)
   if len(selected)==3:break
  group={'source_platform':a.source_platform,'component':component,'tiles':len(sr),'trials':trials,'local_confirmations':[]};src={'name':a.source_platform+'_'+component,'gray':source,'coverage':source_mask,'origin':so};src['features']=features(source,source_mask)
  for candidate in selected:
   if candidate['peak']<.3:continue
   mat=np.array(candidate['matrix_source_native_to_uav_native']);corners=np.array([[so[1],so[0],1],[so[1]+source.shape[1]*2,so[0],1],[so[1]+source.shape[1]*2,so[0]+source.shape[0]*2,1],[so[1],so[0]+source.shape[0]*2,1]])@mat.T
   lo=np.maximum(np.floor((corners.min(axis=0)-np.array([origin[1],origin[0]]))/4-32).astype(int),0);hi=np.minimum(np.ceil((corners.max(axis=0)-np.array([origin[1],origin[0]]))/4+32).astype(int),[reference.shape[1],reference.shape[0]])
   if np.any(hi-lo<64):continue
   # Source is factor2; resize target crop factor4 to factor2 so assess uses
   # identical native/work conversion (FACTOR=2). Crop origin remains explicit.
   crop=reference[lo[1]:hi[1],lo[0]:hi[0]];mask=reference_mask[lo[1]:hi[1],lo[0]:hi[0]]
   dst={'name':'uav_2_local','gray':cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_LINEAR),'coverage':cv2.resize(mask.astype(np.uint8),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)>0,'origin':(int(origin[0]+lo[1]*4),int(origin[1]+lo[0]*4))};dst['features']=features(dst['gray'],dst['coverage'])
   checked=assess(src,dst,'uav_location');checked['coarse_hypothesis']=candidate;group['local_confirmations'].append(checked)
  result['groups'].append(group);save();print(component,'peak',trials[0]['peak'] if trials else None,[(c['status'],c.get('fit_inliers'),c.get('good_independent_windows')) for c in group['local_confirmations']],flush=True)
 result['status']='completed';save()
if __name__=='__main__':main()
