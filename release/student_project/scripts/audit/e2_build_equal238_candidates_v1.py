"""Build N238 alternatives from existing audits and verify adopted robust B geometry."""
import argparse,json,sys,math
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from src.data_audit.e2_common import sha,read_csv,stratified_source_sample
from src.registration.spatial_candidates import native_affine,native_corners,conservative_gap
from scripts.audit.e2_build_equal234_candidates_v1 import normalize,write_csv,STRATA,SEED
N=238
QUOTAS=(('A','Moxitaidi_UAV_0.6m',238),('B','Moxitaidi_SAT',238),('C','Jiuzhai_UAV_0.5m',119),('C','Longxi_UAV',119),('D','Mengdong',48),('D','Hokkaido',48),('D','Palu',48),('D','Lombok',47),('D','Longxi_SAT',47))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();out=a.output_dir.resolve()
 if out.exists():raise FileExistsError(out)
 old=ROOT/'data/interim/splits/e2_equal234_candidates_v1';oldsummary=json.loads((old/'summary.json').read_text())
 for name,h in oldsummary['output_sha256'].items():
  if sha(old/name)!=h:raise ValueError('Original N234 output changed')
 formal=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv';frozen=read_csv(formal)
 if sha(formal)!='8788ed446d7c2e9573ce1e9e8b77bff8a26eae4c0763d4eea7698889210c45ba':raise ValueError('Frozen split changed')
 bmanifest=ROOT/'data/interim/splits/moxitaidi_sat_B_candidates_v3_robust.csv';brows=read_csv(bmanifest);geometry=ROOT/'data/interim/provenance/satellite_B_geometry_candidates_v3.json';geo=json.loads(geometry.read_text())
 if sha(bmanifest)!=geo['primary_robust_manifest_sha256']:raise ValueError('B manifest/geometry hash mismatch')
 if len(brows)!=238 or len({r['filename'] for r in brows})!=238 or len({r['img_sha256'] for r in brows})!=238:raise ValueError('B count/duplicates')
 if Counter(r['component'] for r in brows)!=Counter({'154':234,'156':3,'100':1}) or any(r['approved_for_training']!='False' or r['passes_extra128'].lower()!='true' for r in brows):raise ValueError('Unexpected B components/status/sensitivity')
 if {r['filename'] for r in brows}&set(geo['boundary_sensitive_not_admitted_to_robust']):raise ValueError('Boundary-sensitive tiles unexpectedly included')
 satgrid=ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv';sat={r['filename']:r for r in read_csv(satgrid)};holds=[r for r in frozen if r['split_v1'] in ('val','test')]
 diag=ROOT/'data/interim/registration/mosaic_similarity_diagnostic_v1.json';entry=next(e for e in json.loads(diag.read_text())['results'] if e['name']=='satellite_component_154')
 meta_dir=ROOT/'data/interim/registration/mosaics_v1'
 with np.load(meta_dir/'satellite_component_154.npz') as z:sm=json.loads(str(z['metadata'].item()))
 with np.load(meta_dir/'uav_component_2.npz') as z:um=json.loads(str(z['metadata'].item()))
 matrix154=native_affine(entry['matrix_sat_working_to_uav_working'],sm['downsample_factor'],um['downsample_factor'],np.array([sm['grid_origin_col'],sm['grid_origin_row']])*256,np.array([um['grid_origin_col'],um['grid_origin_row']])*256)
 matrices={'154':[matrix154],'156':[np.array(geo['source_group_screening']['156']['evidence']['matrix_native'])],'100':[np.array(m) for m in geo['sat100_confirmation']['native_transforms_from_two_anchors']]};geomchecks=[];scales=[]
 for comp,ms in matrices.items():
  ratios=[float(np.hypot(m[0,0],m[1,0])) for m in ms];scales.append(dict(component=comp,candidate_count=sum(r['component']==comp for r in brows),native_scale_estimates='|'.join(map(str,ratios)),scale_min=min(ratios),scale_max=max(ratios),interpretation='SAT native pixel to UAV native pixel, local evidence only; no universal B scale'))
 for row in brows:
  if sat[row['filename']]['component']!=row['component']:raise ValueError('Grid/manifest component mismatch')
  gaps=[conservative_gap(native_corners(m,sat[row['filename']]),holds) for m in matrices[row['component']]]
  if min(gaps)<640:raise ValueError('B robust sensitivity failure')
  geomchecks.append(dict(filename=row['filename'],component=row['component'],minimum_gap_native_pixels=min(gaps),passes512=True,passes640=True,approved_for_training=False))
 btable=ROOT/'data/interim/audits/e2_b_candidate_audit_v2/per_image.csv';added=ROOT/'data/interim/audits/e2_b_added4_audit_v1/per_image.csv';cdtable=ROOT/'data/interim/audits/e2_cd_candidate_audit_v1/per_image.csv';cdsummary=ROOT/'data/interim/audits/e2_cd_candidate_audit_v1/summary.json'
 b_expected=next(h for name,h in oldsummary['input_sha256'].items() if name.endswith('e2_b_candidate_audit_v2/per_image.csv'))
 if sha(btable)!=b_expected or sha(cdtable)!=json.loads(cdsummary.read_text())['per_image_csv_sha256']:raise ValueError('Reused audit content changed')
 baudit=read_csv(btable)+read_csv(added);byname={r['filename']:r for r in baudit}
 if len(baudit)!=238 or len(byname)!=238 or set(byname)!={r['filename'] for r in brows}:raise ValueError('B audit composition mismatch')
 for r in brows:
  if any(byname[r['filename']][k+'_sha256']!=r[k+'_sha256'] for k in ['img','mask']):raise ValueError('B audit/candidate hash mismatch')
 training={r['filename'] for r in frozen if r['split_v1']=='train'};aaudit=read_csv(old/'a_train_pool_audit.csv')
 if len(aaudit)!=484 or {r['filename'] for r in aaudit}!=training:raise ValueError('A train pool mismatch')
 pool=[normalize(r,'A','Moxitaidi_UAV_0.6m') for r in aaudit]+[normalize(r,'B','Moxitaidi_SAT') for r in baudit]+[normalize(r,r['unit'],r['source']) for r in read_csv(cdtable)]
 selected=[];allocations=[]
 for unit,source,n in QUOTAS:
  rows=[r for r in pool if r['unit']==unit and r['source']==source];chosen,allocation=stratified_source_sample(rows,n,unit,source,STRATA,SEED);selected.extend(chosen);allocations.extend(allocation)
 selected.sort(key=lambda r:(r['unit'],r['source'],r['filename']))
 for r in selected:r['selection_status']='E2_equal238_candidate_v1'
 if Counter(r['unit'] for r in selected)!=Counter({u:238 for u in 'ABCD'}) or len({(r['source'],r['filename']) for r in selected})!=952:raise ValueError('Selected count/duplicates')
 if {r['filename'] for r in selected if r['unit']=='B'}!={r['filename'] for r in brows}:raise ValueError('B not retained in full')
 oldrows=read_csv(old/'all_candidates.csv');oldset={(r['unit'],r['source'],r['filename']) for r in oldrows};newset={(r['unit'],r['source'],r['filename']) for r in selected};diff=[];changes={}
 for u in 'ABCD':
  previous={k for k in oldset if k[0]==u};current={k for k in newset if k[0]==u};changes[u]={'retained':len(previous&current),'added':len(current-previous),'removed':len(previous-current),'old_is_subset':previous<=current}
 for status,items in [('retained',oldset&newset),('added',newset-oldset),('removed',oldset-newset)]:
  for u,s,n in sorted(items):diff.append(dict(unit=u,source=s,filename=n,change=status))
 out.mkdir(parents=True,exist_ok=False)
 write_csv(out/'all_candidates.csv',selected);write_csv(out/'allocation.csv',allocations);write_csv(out/'changes_from234.csv',diff);write_csv(out/'b_geometry_checks.csv',geomchecks);write_csv(out/'b_component_scales.csv',scales)
 for u in 'ABCD':write_csv(out/f'{u}_candidates.csv',[r for r in selected if r['unit']==u])
 inputs=[old/'summary.json',old/'a_train_pool_audit.csv',formal,bmanifest,geometry,btable,added,cdtable,cdsummary,diag]
 summary={'status':'candidate_only_not_approved','sampling_seed':SEED,'training_seeds_proposed':[17,42,123],'all_models_share_training_manifest':True,'counts':dict(Counter(r['unit'] for r in selected)),'source_quotas':[dict(unit=u,source=s,quota=q) for u,s,q in QUOTAS],'strata_order':STRATA,'sampling':'Same seed derivation and source-specific valid-positive strata as N234; largest remainder ties by stratum order, no replacement. Labels/distributions not matched across units.','changes_from234':changes,'B_latest_spatial_pool':238,'B_base512_diagnostic_pool':242,'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in inputs},'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/data_audit/e2_common.py',ROOT/'scripts/audit/e2_build_equal234_candidates_v1.py',ROOT/'src/registration/spatial_candidates.py']},'output_sha256':{p.name:sha(p) for p in out.glob('*.csv')},'limitations':['N238/source quotas remain alternatives, not a formal training decision.','B has per-component scales near1 and near2, no uniform2x upsample generated.','Equal tile counts do not imply equal independent coverage or identical label distributions.','Old N234 and A484 retained; A238 requires an independent training run.','No target holdout imagery/labels read and no training launched.']}
 (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n');print(json.dumps({'counts':summary['counts'],'changes':changes},indent=2))
 for unit,source,n in QUOTAS:print(unit,source,n,[a['selected_count'] for a in allocations if a['source']==source])
if __name__=='__main__':main()
