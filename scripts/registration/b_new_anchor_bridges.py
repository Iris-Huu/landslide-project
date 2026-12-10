"""One bounded propagation round using newly confirmed SAT156, never forced merges."""
import json,sys,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,rasterio
from scripts.registration.expand_b_spatial import load_group,assess
from src.data_audit.e2_common import read_csv,sha
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 cv2.setNumThreads(2);cv2.setRNGSeed(42)
 sat=read_csv(ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv');uav=read_csv(ROOT/'data/interim/reconstructed_grids/uav_grid_coordinates_v2.csv');cache={};anchor=load_group('sat','156',sat,cache);records=[]
 for platform,component in [('sat',c) for c in ['148','157','153','161','160','150','151','155','162','159','164']]+[('uav','1'),('uav','3')]:
  src=load_group(platform,component,sat if platform=='sat' else uav,cache);result=assess(src,anchor,'sat_bridge' if platform=='sat' else 'uav_location');records.append(result);print(src['name'],'-> sat156',result['status'],result.get('fit_inliers'),result.get('good_independent_windows'),flush=True)
  a.output.write_text(json.dumps({'anchor':'sat156 confirmed independently to uav2','relations':records,'source':'one bounded new-anchor round; no labels, component IDs not merged'},indent=2)+'\n')
if __name__=='__main__':main()
