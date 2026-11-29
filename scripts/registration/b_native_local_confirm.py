"""Confirm saved coarse hypotheses using native-resolution-derived local UAV references."""
import argparse,json,sys,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,rasterio
from scripts.registration.incremental_b_groups import mosaic
from scripts.registration.expand_b_spatial import features,assess
from src.data_audit.e2_common import read_csv,sha
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--coarse-file',type=Path,default=ROOT/'data/interim/registration/b_partial_search_v1/search.json');a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(2);cv2.setRNGSeed(42)
 coarsepath=a.coarse_file.resolve();coarse=json.loads(coarsepath.read_text());sat=read_csv(ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv');uav=[r for r in read_csv(ROOT/'data/interim/reconstructed_grids/uav_grid_coordinates_v2.csv') if r['component']=='2']
 results={'status':'started','correction':'Earlier partial local confirmations upsampled factor4 UAV to factor2; this check derives local reference directly from original UAV RGB at factor2. No coarse search repeated.','input_sha256':{str(coarsepath.relative_to(ROOT)):sha(coarsepath)},'groups':[]}
 for g in coarse['groups']:
  component=g['component'];source,mask,origin=mosaic([r for r in sat if r['component']==component],ROOT/'data/raw/CAS/Moxitaidi_SAT/img',2);src={'name':'sat_'+component,'gray':source,'coverage':mask,'origin':origin};src['features']=features(source,mask);checks=[];seen=[]
  for local in g['local_confirmations']:
   hypothesis=local['coarse_hypothesis'];mat=np.array(hypothesis.get('matrix_source_native_to_uav_native',hypothesis.get('matrix_sat_native_to_uav_native')));center=np.array([origin[1]+source.shape[1],origin[0]+source.shape[0],1]);point=mat@center
   if any(np.linalg.norm(point-p)<256 for p in seen):continue
   seen.append(point)
   corners=np.array([[origin[1],origin[0],1],[origin[1]+source.shape[1]*2,origin[0],1],[origin[1]+source.shape[1]*2,origin[0]+source.shape[0]*2,1],[origin[1],origin[0]+source.shape[0]*2,1]])@mat.T;lo=corners.min(axis=0)-128;hi=corners.max(axis=0)+128
   rows=[r for r in uav if int(r['grid_col'])*256<hi[0] and int(r['grid_col'])*256+512>lo[0] and int(r['grid_row'])*256<hi[1] and int(r['grid_row'])*256+512>lo[1]]
   if not rows:continue
   target,tm,to=mosaic(rows,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m/img',2);dst={'name':'uav_2_local_native','gray':target,'coverage':tm,'origin':to};dst['features']=features(target,tm)
   result=assess(src,dst,'uav_location');result['coarse_hypothesis']=hypothesis;checks.append(result)
   if result['status']=='supported_group_relation':
    # A transform must also remain consistent with the independent coarse location.
    refined=np.array(result['matrix_native']);difference=float(np.linalg.norm(refined@center-point));result['coarse_center_difference_native_pixels']=difference
    if difference>128:result['status']='coarse_fine_location_inconsistent'
   if result['status']=='supported_group_relation':break
  results['groups'].append({'component':component,'tiles':sum(r['component']==component for r in sat),'confirmations':checks})
  (a.output_dir/'search.json').write_text(json.dumps(results,indent=2)+'\n');print(component,[(r['status'],r.get('fit_inliers'),r.get('holdout_inliers'),r.get('good_independent_windows')) for r in checks],flush=True)
 results['status']='completed';(a.output_dir/'search.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
