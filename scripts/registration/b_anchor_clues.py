"""Only previously evidenced SAT099/100 singleton groups; no blind tile sweep."""
import json,sys,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,rasterio
from src.data_audit.e2_common import read_csv
from scripts.registration.incremental_b_groups import mosaic
from scripts.registration.expand_b_spatial import features,assess
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 cv2.setNumThreads(2);cv2.setRNGSeed(42)
 sat=read_csv(ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv');uav=read_csv(ROOT/'data/interim/reconstructed_grids/uav_grid_coordinates_v2.csv');anchor=next(r for r in uav if r['filename']=='luding_UAV0519.tif');cx=int(anchor['grid_col'])*256+256;cy=int(anchor['grid_row'])*256+256
 rows=[r for r in uav if r['component']=='2' and abs(int(r['grid_col'])*256+256-cx)<2048 and abs(int(r['grid_row'])*256+256-cy)<2048]
 image,mask,origin=mosaic(rows,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m/img',2);dst={'name':'uav_2_prior519_neighborhood','gray':image,'coverage':mask,'origin':origin,'factor':2};dst['features']=features(image,mask);results=[]
 for name in ['Moxitaidi_Satellite099.tif','Moxitaidi_Satellite100.tif']:
  r=next(r for r in sat if r['filename']==name);image,mask,origin=mosaic([r],ROOT/'data/raw/CAS/Moxitaidi_SAT/img',1);src={'name':'sat_'+r['component'],'gray':image,'coverage':mask,'origin':origin,'factor':1};src['features']=features(image,mask);check=assess(src,dst,'uav_location');results.append(check);print(name,check['status'],check.get('fit_inliers'),check.get('holdout_inliers'),check.get('good_independent_windows'),flush=True)
 a.output.write_text(json.dumps({'scope':'Limited search of only two previous positive anchor clues, original native scale near2; no masks/model scores','relations':results},indent=2)+'\n')
if __name__=='__main__':main()
