"""Recheck native/work mosaic conversion and B holdout separation, without imagery."""
import json,sys,struct,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.data_audit.e2_common import sha,read_csv

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 gp=ROOT/'data/interim/provenance/satellite_B_geometry_candidates_v1.json';geo=json.loads(gp.read_text());dp=ROOT/'data/interim/registration/mosaic_similarity_diagnostic_v1.json';diag=json.loads(dp.read_text())
 for name,h in geo['input_sha256'].items():
  if sha(ROOT/name)!=h:raise ValueError(f'input hash changed {name}')
 sat={r['filename']:r for r in read_csv(ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv')}
 holds=[r for r in read_csv(ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv') if r['split_v1'] in ('val','test')]
 entries={r['name'].split('_')[-1]:r for r in diag['results'] if 'matrix_sat_working_to_uav_working' in r};results={}
 with np.load(ROOT/'data/interim/registration/mosaics_v1/uav_component_2.npz') as z:um=json.loads(str(z['metadata'].item()))
 for comp in ['154','158']:
  with np.load(ROOT/f'data/interim/registration/mosaics_v1/satellite_component_{comp}.npz') as z:sm=json.loads(str(z['metadata'].item()))
  mat=np.array(entries[comp]['matrix_sat_working_to_uav_working']);errors=[];gaps=[];passes={m:0 for m in (0,32,64,128)}
  for tile in [t for t in geo['tiles'] if t['component']==comp]:
   row=sat[tile['filename']];x=(int(row['grid_col'])-sm['grid_origin_col'])*256/sm['downsample_factor'];y=(int(row['grid_row'])-sm['grid_origin_row'])*256/sm['downsample_factor'];size=512/sm['downsample_factor']
   corners=np.array([[x,y,1],[x+size,y,1],[x+size,y+size,1],[x,y+size,1]])@mat.T*um['downsample_factor'];corners+=np.array([um['grid_origin_col'],um['grid_origin_row']])*256
   errors.append(float(np.max(abs(corners-np.array(tile['uav_native_corners_xy'])))))
   lo=corners.min(axis=0);hi=corners.max(axis=0)
   gap=min(max(int(h['grid_col'])*256-hi[0],lo[0]-(int(h['grid_col'])*256+512),int(h['grid_row'])*256-hi[1],lo[1]-(int(h['grid_row'])*256+512),0) for h in holds)
   gaps.append(gap)
   for margin in passes:passes[margin]+=int(gap>=512+margin)
  if max(errors)>1e-6:raise ValueError('Native corner mismatch')
  results[comp]={'native_scale':entries[comp]['working_scale']*um['downsample_factor']/sm['downsample_factor'],'working_scale':entries[comp]['working_scale'],'sat_downsample':sm['downsample_factor'],'uav_downsample':um['downsample_factor'],'max_saved_corner_difference':max(errors),'candidate_counts_by_extra_pixels':passes,'min_holdout_bbox_gap_pixels':min(gaps),'max_holdout_bbox_gap_pixels':max(gaps)}
 shp=ROOT/'data/raw/CAS/study_areas_shp.zip';areas=[]
 with zipfile.ZipFile(shp) as z:
  for name in z.namelist():
   if not name.endswith('.shp'):continue
   b=z.read(name);bbox=struct.unpack('<4d',b[36:68]);dbf=z.read(name[:-4]+'.dbf');header=struct.unpack('<H',dbf[8:10])[0];fields=[dbf[i:i+11].split(b'\x00')[0].decode('ascii','replace') for i in range(32,header-1,32)]
   areas.append({'member':name,'bbox':bbox,'dbf_fields':fields,'prj':z.read(name[:-4]+'.prj').decode('utf-8','replace')})
 payload={'input_sha256':{str(gp.relative_to(ROOT)):sha(gp),str(dp.relative_to(ROOT)):sha(dp),str(shp.relative_to(ROOT)):sha(shp)},'native_conversion':'native_scale = working_scale * UAV_downsample / SAT_downsample; origins included','components':results,'study_areas':areas,'study_area_use':'Area polygons only; no filename-to-tile geotransform. Cannot directly locate unreferenced TIFF tiles.','B_candidate_count':results['154']['candidate_counts_by_extra_pixels'][0],'training_approved':False,'scope':'Geometry only; existing 154 local NCC offsets 4-16.49 native px are diagnostics, not global error bounds. 158 fails isolation even under existing transform; 148 remains unlocated, not admitted. Early SAT100 native scale about 2 is local evidence, not a universal ratio.'}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(results,indent=2));print('study area shapefiles',len(areas))
if __name__=='__main__':main()
