"""Version the candidate manifests after confirming the pre-existing SAT100 clue."""
import csv,json,io,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,rasterio
from src.data_audit.e2_common import sha,read_csv

def main():
 import argparse
 argparse.ArgumentParser(description=__doc__).parse_args()
 proof=ROOT/'data/interim/registration/sat100_independent_windows_v1.json';e=json.loads(proof.read_text())
 if not e['reliable_and_robust']:raise ValueError('SAT100 not confirmed')
 base=ROOT/'data/interim/splits';old=read_csv(base/'moxitaidi_sat_B_candidates_v2.csv');robust=read_csv(base/'moxitaidi_sat_B_candidates_v2_robust.csv');directory=ROOT/'data/raw/CAS/Moxitaidi_SAT';ip=directory/'img'/e['filename'];mp=directory/'mask'/e['filename'];ih=sha(ip);mh=sha(mp)
 if ih in {r['img_sha256'] for r in old} or e['filename'] in {r['filename'] for r in old}:raise ValueError('Duplicate image')
 with rasterio.open(ip) as ds:image=ds.read()
 with rasterio.open(mp) as ds:mask=ds.read()
 if image.shape!=(3,512,512) or image.dtype!=np.uint8 or mask.shape!=(1,512,512) or mask.dtype!=np.uint8 or not np.isin(mask,[0,1]).all():raise ValueError('New image/mask basic check failed')
 row={'platform':'SAT','filename':e['filename'],'component':'100','selection_status':'B_candidate_v3','buffer_uav_native_pixels':'512','approved_for_training':'False','img_sha256':ih,'mask_sha256':mh,'min_holdout_bbox_gap_native_pixels':min(e['min_holdout_gaps_for_two_models']),'passes_extra128':True,'evidence':str(proof.relative_to(ROOT))}
 outputs={}
 for name,previous in [('moxitaidi_sat_B_candidates_v3_geometry512.csv',old),('moxitaidi_sat_B_candidates_v3_robust.csv',robust)]:
  target=base/name
  with target.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows([dict(r,selection_status='B_candidate_v3') for r in previous]+[row])
  outputs[str(target.relative_to(ROOT))]={'sha256':sha(target),'count':len(previous)+1}
 previous=ROOT/'data/interim/provenance/satellite_B_geometry_candidates_v2.json';p=json.loads(previous.read_text());p.update(version=3,parent_geometry_record=str(previous.relative_to(ROOT)),parent_geometry_sha256=sha(previous),sat100_confirmation=e,sat100_confirmation_sha256=sha(proof),robust_added_candidates=4,robust_total_candidates=238,base512_added_candidates=8,base512_total_candidates=242,final_total_counts_by_extra_pixels={'0':242,'32':238,'64':238,'128':238},current_manifests=outputs,primary_robust_manifest='data/interim/splits/moxitaidi_sat_B_candidates_v3_robust.csv',primary_robust_manifest_sha256=outputs['data/interim/splits/moxitaidi_sat_B_candidates_v3_robust.csv']['sha256'])
 p.update(added_candidates=8,total_candidates=242,new_counts_by_extra_pixels={'0':8,'32':4,'64':4,'128':4},total_counts_by_extra_pixels={'0':242,'32':238,'64':238,'128':238},manifest='data/interim/splits/moxitaidi_sat_B_candidates_v3_geometry512.csv',manifest_sha256=outputs['data/interim/splits/moxitaidi_sat_B_candidates_v3_geometry512.csv']['sha256'])
 p['source_group_screening']['100']={'screened_full_group':1,'candidate_counts_by_extra_pixels':{'0':1,'32':1,'64':1,'128':1},'evidence':e}
 (ROOT/'data/interim/provenance/satellite_B_geometry_candidates_v3.json').write_text(json.dumps(p,indent=2)+'\n');print('original234 + new4 = robust238; base512 geometric diagnostic242')
if __name__=='__main__':main()
