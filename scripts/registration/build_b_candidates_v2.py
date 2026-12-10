"""Screen complete newly located groups; retain immutable original B234 list."""
import csv,json,sys,io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,cv2,rasterio
from src.data_audit.e2_common import sha,read_csv
from src.registration.spatial_candidates import native_corners,conservative_gap

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--geometry-output',type=Path,required=True);a=p.parse_args();a.output=a.output.resolve();a.geometry_output=a.geometry_output.resolve()
 if a.geometry_output.exists():raise FileExistsError('Completed geometry output already exists')
 oldpath=ROOT/'data/interim/splits/moxitaidi_sat_B_candidates_v1.csv';old=read_csv(oldpath);oldhash=sha(oldpath);assert len(old)==234
 audits=read_csv(ROOT/'data/interim/splits/e2_equal234_candidates_v1/B_candidates.csv');known_hashes={r['img_sha256'] for r in audits}
 sat=read_csv(ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv');holdouts=[r for r in read_csv(ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv') if r['split_v1'] in ('val','test')]
 evidence=ROOT/'data/interim/registration/b_native_local_v1/search.json';x=json.loads(evidence.read_text());geometry=[];new=[];counts={str(e):0 for e in [0,32,64,128]};allgroups={}
 for g in x['groups']:
  reliable=next((c for c in g['confirmations'] if c['status']=='supported_group_relation'),None)
  if reliable is None:continue
  component=g['component'];matrix=np.array(reliable['matrix_native']);hull=cv2.convexHull(np.float32(reliable['source_supported_points_native']));group_counts={str(e):0 for e in [0,32,64,128]}
  for row in [r for r in sat if r['component']==component]:
   corners=native_corners(matrix,row);gap=conservative_gap(corners,holdouts);center=((int(row['grid_col'])+.0)*256+256,(int(row['grid_row'])+.0)*256+256);distance=cv2.pointPolygonTest(hull,center,True);supported=distance>=-512
   flags={str(m):bool(supported and gap>=512+m) for m in [0,32,64,128]}
   rec={'filename':row['filename'],'component':component,'corners_uav_native_xy':corners.tolist(),'source_center_distance_to_support_hull_pixels':float(distance),'local_support':bool(supported),'min_holdout_bbox_gap_native_pixels':gap,'passes_by_extra_pixels':flags,'approved_for_training':False};geometry.append(rec)
   for m in counts:counts[m]+=int(flags[m]);group_counts[m]+=int(flags[m])
   if not flags['0']:continue
   directory=ROOT/'data/raw/CAS/Moxitaidi_SAT';ip=directory/'img'/row['filename'];mp=directory/'mask'/row['filename'];ih=sha(ip);mh=sha(mp)
   if ih in known_hashes:raise ValueError('Duplicate image bytes; cannot increase count')
   with rasterio.Env(GDAL_PAM_ENABLED='NO'):
    with rasterio.open(ip) as ds:image=ds.read()
    with rasterio.open(mp) as ds:mask=ds.read()
   if image.shape!=(3,512,512) or image.dtype!=np.uint8 or mask.shape!=(1,512,512) or mask.dtype!=np.uint8 or not np.isin(mask,[0,1]).all():raise ValueError('New candidate image/mask basic check failed')
   known_hashes.add(ih);new.append({'platform':'SAT','filename':row['filename'],'component':component,'selection_status':'B_candidate_v2','buffer_uav_native_pixels':'512','approved_for_training':'False','img_sha256':ih,'mask_sha256':mh,'min_holdout_bbox_gap_native_pixels':gap,'passes_extra128':flags['128'],'evidence':str(evidence.relative_to(ROOT))})
  allgroups[component]={'screened_full_group':sum(r['component']==component for r in sat),'candidate_counts_by_extra_pixels':group_counts,'evidence':reliable}
 fields=['platform','filename','component','selection_status','buffer_uav_native_pixels','approved_for_training','img_sha256','mask_sha256','min_holdout_bbox_gap_native_pixels','passes_extra128','evidence'];byname={r['filename']:r for r in audits};rows=[]
 for r in old:
  rows.append(dict(r,selection_status='B_candidate_v2',img_sha256=byname[r['filename']]['img_sha256'],mask_sha256=byname[r['filename']]['mask_sha256'],min_holdout_bbox_gap_native_pixels='',passes_extra128=True,evidence='data/interim/provenance/b_coordinate_review_v2.json'))
 rows+=new
 if len({r['filename'] for r in rows})!=len(rows):raise ValueError('Duplicate candidate filename')
 a.output.parent.mkdir(parents=True,exist_ok=True)
 buffer=io.StringIO(newline='');w=csv.DictWriter(buffer,fieldnames=fields);w.writeheader();w.writerows(rows);encoded=buffer.getvalue().encode('utf-8')
 if a.output.exists():
  if a.output.read_bytes()!=encoded:raise ValueError('Existing candidate output differs; no overwrite')
 else:
  with a.output.open('xb') as stream:stream.write(encoded)
 payload={'original_candidates':234,'added_candidates':len(new),'total_candidates':len(rows),'buffer_native_pixels':512,'new_counts_by_extra_pixels':counts,'total_counts_by_extra_pixels':{m:234+counts[m] for m in counts},'source_group_screening':allgroups,'tiles':geometry,'manifest':str(a.output.relative_to(ROOT)),'manifest_sha256':sha(a.output),'old_manifest_sha256':oldhash,'new_evidence_sha256':sha(evidence),'scope':'Candidates only, no formal training approval; original split roles unchanged.','uncertainty':'Held-out and separated raster support are diagnostics, not guaranteed global error bounds. Extra margins remain sensitivity settings. Unlocated groups excluded, matching an unconnected UAV group alone is insufficient.'}
 a.geometry_output.parent.mkdir(parents=True,exist_ok=True);a.geometry_output.write_text(json.dumps(payload,indent=2)+'\n')
 assert sha(oldpath)==oldhash
 print(json.dumps({k:payload[k] for k in ['original_candidates','added_candidates','total_candidates','new_counts_by_extra_pixels','total_counts_by_extra_pixels']},indent=2))
if __name__=='__main__':main()
