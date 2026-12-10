"""Small overlays for newly supported geometric relations; no labels."""
import json,sys,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,rasterio
from scripts.registration.incremental_b_groups import mosaic
from src.data_audit.e2_common import read_csv
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 sat=read_csv(ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv');uav=read_csv(ROOT/'data/interim/reconstructed_grids/uav_grid_coordinates_v2.csv')
 search=json.loads((ROOT/'data/interim/registration/b_expansion_v2/search.json').read_text());s148=next(r for r in search['relations'] if r['source']=='sat_148' and r['status']=='supported_group_relation');native=json.loads((ROOT/'data/interim/registration/b_native_local_v1/search.json').read_text());s156=next(c for g in native['groups'] if g['component']=='156' for c in g['confirmations'] if c['status']=='supported_group_relation')
 for component,target_component,relation in [('148','1',s148),('156','2',s156)]:
  source,sm,so=mosaic([r for r in sat if r['component']==component],ROOT/'data/raw/CAS/Moxitaidi_SAT/img',2);mat=np.array(relation['matrix_native']);original_target_origin=mat[:,2]-np.array(relation['matrix_working'])[:,2]*2+mat[:,:2]@np.array([so[1],so[0]])
  centers=[np.array(c['center_target_working_xy'])*2+original_target_origin for c in relation['independent_windows'][:3]];lo=np.min(centers,axis=0)-256;hi=np.max(centers,axis=0)+256
  rows=[r for r in uav if r['component']==target_component and int(r['grid_col'])*256<hi[0] and int(r['grid_col'])*256+512>lo[0] and int(r['grid_row'])*256<hi[1] and int(r['grid_row'])*256+512>lo[1]]
  reference,rm,to=mosaic(rows,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m/img',2);warp=np.column_stack([mat[:,:2],(mat[:,:2]@np.array([so[1],so[0]])+mat[:,2]-np.array([to[1],to[0]]))/2]);aligned=cv2.warpAffine(source,warp,(reference.shape[1],reference.shape[0]))
  panels=[]
  for center in centers:
   x,y=np.rint((center-np.array([to[1],to[0]]))/2).astype(int);sl=np.s_[y-64:y+64,x-64:x+64];s=np.clip(aligned[sl],0,255).astype(np.uint8);t=np.clip(reference[sl],0,255).astype(np.uint8)
   row=np.concatenate([np.stack([s,s,s],-1),np.stack([t,t,t],-1),np.stack([s,t,t],-1)],axis=1);panels.append(cv2.resize(row,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST))
  out=np.concatenate(panels,axis=0);cv2.imwrite(str(a.output_dir/f'sat{component}_uav{target_component}_source_target_overlay.png'),cv2.cvtColor(out,cv2.COLOR_RGB2BGR))
if __name__=='__main__':main()
