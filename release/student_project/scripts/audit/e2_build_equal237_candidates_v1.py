"""Build and verify four N237 candidate lists, using only training-source imagery."""
import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.data_audit.e2_common import sha, read_csv, stratified_source_sample
from src.metrics.checkpoint_evaluation import read_tile
from src.registration.spatial_candidates import native_affine, native_corners, conservative_gap
from scripts.audit.e2_build_equal234_candidates_v1 import normalize, STRATA

QUOTAS = (('A','Moxitaidi_UAV_0.6m',237),('B','Moxitaidi_SAT',237),
          ('C','Jiuzhai_UAV_0.5m',119),('C','Longxi_UAV',118),
          ('D','Mengdong',48),('D','Hokkaido',48),('D','Palu',47),
          ('D','Lombok',47),('D','Longxi_SAT',47))
SAMPLING_SEED = 17


def buffer_intersections(corners, buffers):
    # Conservative axis-aligned bounding boxes: touching is treated as intersection.
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    intersected = []
    for row in buffers:
        x, y = int(row['grid_col'])*256, int(row['grid_row'])*256
        if hi[0] >= x and lo[0] <= x+512 and hi[1] >= y and lo[1] <= y+512:
            intersected.append(row['filename'])
    return intersected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists(): raise FileExistsError(out)
    old238 = ROOT/'data/interim/splits/e2_equal238_candidates_v1/summary.json'
    prior = json.loads(old238.read_text())
    # Pin all reused audits/geometry exactly as recorded by the prior audit.
    for name, digest in prior['input_sha256'].items():
        if sha(ROOT/name) != digest: raise ValueError(f'Prior audited input changed: {name}')
    old234 = ROOT/'data/interim/splits/e2_equal234_candidates_v1'
    a_path = old234/'a_train_pool_audit.csv'
    if sha(a_path) != prior['input_sha256'][str(a_path.relative_to(ROOT))]: raise ValueError('A audit mismatch')
    frozen_path = ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
    frozen = read_csv(frozen_path)
    expected = Counter(train=484,val=71,test=149,buffer=57,excluded=223)
    if Counter(r['split_v1'] for r in frozen) != expected: raise ValueError('Frozen A split counts changed')
    train_names = {r['filename'] for r in frozen if r['split_v1']=='train'}
    forbidden_names = {r['filename'] for r in frozen if r['split_v1']!='train'}
    if train_names & forbidden_names or len(train_names) != 484: raise ValueError('Frozen split overlap')
    a_audit = read_csv(a_path)
    if len(a_audit)!=484 or {r['filename'] for r in a_audit}!=train_names: raise ValueError('A training pool mismatch')
    bpath = ROOT/'data/interim/splits/moxitaidi_sat_B_candidates_v3_robust.csv'
    brows = read_csv(bpath)
    if len(brows)!=238 or Counter(r['component'] for r in brows)!=Counter({'154':234,'156':3,'100':1}):
        raise ValueError('B238 source composition changed')
    removed = [r for r in brows if r['filename']=='Moxitaidi_Satellite100.tif']
    if len(removed)!=1 or removed[0]['component']!='100': raise ValueError('Satellite100 missing or duplicate')
    brows = [r for r in brows if r['filename']!='Moxitaidi_Satellite100.tif']
    if len(brows)!=237 or Counter(r['component'] for r in brows)!=Counter({'154':234,'156':3}):
        raise ValueError('Unexpected B237 composition; no replacement performed')
    if len({r['filename'] for r in brows})!=237 or len({r['img_sha256'] for r in brows})!=237:
        raise ValueError('Duplicate B name or image content')
    if any(r['approved_for_training']!='False' or r['passes_extra128'].lower()!='true' for r in brows):
        raise ValueError('Unexpected B238 candidate status')
    b_audit = read_csv(ROOT/'data/interim/audits/e2_b_candidate_audit_v2/per_image.csv')
    b_audit += read_csv(ROOT/'data/interim/audits/e2_b_added4_audit_v1/per_image.csv')
    byname = {r['filename']:r for r in b_audit}
    if len(b_audit)!=238 or len(byname)!=238: raise ValueError('B audit duplication')
    for r in brows:
        if r['filename'] not in byname or any(r[k+'_sha256']!=byname[r['filename']][k+'_sha256'] for k in ('img','mask')):
            raise ValueError(f"B audit mismatch: {r['filename']}")
    cd_path = ROOT/'data/interim/audits/e2_cd_candidate_audit_v1/per_image.csv'
    cd_audit = read_csv(cd_path)
    pool = [normalize(r,'A','Moxitaidi_UAV_0.6m') for r in a_audit]
    pool += [normalize(r,'B','Moxitaidi_SAT') for r in byname.values() if r['filename']!='Moxitaidi_Satellite100.tif']
    pool += [normalize(r,r['unit'],r['source']) for r in cd_audit]
    selected=[]; allocations=[]
    for unit, source, quota in QUOTAS:
        candidates=[r for r in pool if r['unit']==unit and r['source']==source]
        if len({r['filename'] for r in candidates})!=len(candidates): raise ValueError(f'Duplicate source pool: {source}')
        if unit=='B':
            chosen=sorted(candidates,key=lambda r:r['filename'])
            if len(chosen)!=quota:raise ValueError('B must use all 237 without replacements')
            allocations.extend({'unit':unit,'source':source,'stratum':s,
                                'pool_count':sum(r['stratum']==s for r in candidates),
                                'selected_count':sum(r['stratum']==s for r in chosen),
                                'derived_sampling_seed':None} for s in STRATA)
        else:
            chosen, details = stratified_source_sample(candidates,quota,unit,source,STRATA,SAMPLING_SEED)
            replay, _ = stratified_source_sample(candidates,quota,unit,source,STRATA,SAMPLING_SEED)
            if [r['filename'] for r in chosen]!=[r['filename'] for r in replay]:raise ValueError('Sampling replay differs')
            allocations.extend(details)
        selected.extend(chosen)
    if Counter(r['unit'] for r in selected)!=Counter({u:237 for u in 'ABCD'}):raise ValueError('Unit count mismatch')
    if any(r['filename'] not in train_names or r['filename'] in forbidden_names for r in selected if r['unit']=='A'):
        raise ValueError('A selection contains non-training tile')
    # Exactly the existing transforms and existing conservative gap implementation.
    satgrid = ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv'
    sat = {r['filename']:r for r in read_csv(satgrid)}
    holds = {split:[r for r in frozen if r['split_v1']==split] for split in ('val','test','buffer')}
    diag_path = ROOT/'data/interim/registration/mosaic_similarity_diagnostic_v1.json'
    geo_path = ROOT/'data/interim/provenance/satellite_B_geometry_candidates_v3.json'
    diag=json.loads(diag_path.read_text());geo=json.loads(geo_path.read_text())
    if sha(bpath)!=geo['primary_robust_manifest_sha256']:raise ValueError('B geometry manifest hash mismatch')
    entry=next(e for e in diag['results'] if e['name']=='satellite_component_154')
    metadata_dir=ROOT/'data/interim/registration/mosaics_v1'
    with np.load(metadata_dir/'satellite_component_154.npz') as z:sm=json.loads(str(z['metadata'].item()))
    with np.load(metadata_dir/'uav_component_2.npz') as z:um=json.loads(str(z['metadata'].item()))
    matrix154=native_affine(entry['matrix_sat_working_to_uav_working'],sm['downsample_factor'],um['downsample_factor'],
        np.array([sm['grid_origin_col'],sm['grid_origin_row']])*256,np.array([um['grid_origin_col'],um['grid_origin_row']])*256)
    matrices={'154':matrix154,'156':np.asarray(geo['source_group_screening']['156']['evidence']['matrix_native'])}
    geometry={}; failures=[]
    for row in brows:
        name=row['filename']; component=row['component']
        if sat[name]['component']!=component:raise ValueError(f'B grid component mismatch: {name}')
        corners=native_corners(matrices[component],sat[name])
        gaps={split:conservative_gap(corners,holds[split]) for split in ('val','test')}
        intersections=buffer_intersections(corners,holds['buffer'])
        info={'component':component,'min_val_gap_native_px':gaps['val'],'min_test_gap_native_px':gaps['test'],
              'buffer_intersection_count':len(intersections),'buffer_intersections':'|'.join(intersections),
              'passes_512_and_extra128':min(gaps.values())>=640}
        geometry[name]=info
        if not info['passes_512_and_extra128'] or intersections:
            failures.append({'filename':name,**info})
    if failures:raise ValueError('B geometry failures; no replacement: '+json.dumps(failures,ensure_ascii=False))
    # Check every selected pair and recompute validity and fractions, with no val/test imagery.
    for unit in 'ABCD':
        rows=[r for r in selected if r['unit']==unit]
        for key in ('filename','img_path','img_sha256'):
            if len({r[key] for r in rows})!=237:raise ValueError(f'Duplicate {key} in {unit}')
    stats={u:{'count':0,'valid_pixels':0,'valid_positive_pixels':0,'excluded_pixels':0} for u in 'ABCD'}
    for index,row in enumerate(sorted(selected,key=lambda r:(r['unit'],r['source'],r['filename'])),1):
        name=row['filename']
        if Path(name).name!=name:raise ValueError(f'Unsafe filename: {name}')
        for kind in ('img','mask'):
            path=(ROOT/row[kind+'_path']).resolve()
            if not path.is_relative_to(ROOT/'data/raw/CAS') or path.name!=name or path.parent.name!=kind or path.parent.parent.name!=row['source']:
                raise ValueError(f'Pair/source mismatch: {name} {kind}')
        image,label,valid=read_tile(row,ROOT,512)
        n=int(valid.sum()); positives=int(((label==1)&valid).sum())
        if not n or ((label==1)&~valid).any():raise ValueError(f'NoData validity failure: {name}')
        fraction=positives/n
        if abs(fraction-float(row['provisional_valid_positive_fraction']))>1e-12:
            raise ValueError(f'Valid positive fraction differs from audit: {name}')
        if abs(float((label==1).mean())-float(row['full_positive_fraction']))>1e-12:
            raise ValueError(f'Full positive fraction differs from audit: {name}')
        row.update(valid_pixels=n, valid_positive_pixels=positives, excluded_pixels=int(valid.size-n),
                   provisional_valid_positive_fraction=fraction, approved_for_training=False,
                   selection_status='E2_equal237_candidate_v1')
        if row['unit']=='B':row.update(geometry[name])
        s=stats[row['unit']];s['count']+=1;s['valid_pixels']+=n;s['valid_positive_pixels']+=positives;s['excluded_pixels']+=int(valid.size-n)
        if index%237==0:print(f'checked {index}/948 training-source pairs',flush=True)
    for value in stats.values():value['pooled_valid_positive_fraction']=value['valid_positive_pixels']/value['valid_pixels']
    out.mkdir(parents=True,exist_ok=False)
    output_hashes={}
    for unit in 'ABCD':
        rows=sorted((r for r in selected if r['unit']==unit),key=lambda r:(r['source'],r['filename']))
        fields=list(dict.fromkeys(k for row in rows for k in row))
        path=out/f'{unit}_candidates.csv'
        with path.open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        output_hashes[path.name]=sha(path)
    source_files=[Path(__file__),ROOT/'src/data_audit/e2_common.py',ROOT/'src/data/nodata_v1.py',
                  ROOT/'src/metrics/checkpoint_evaluation.py',ROOT/'src/registration/spatial_candidates.py',
                  ROOT/'scripts/audit/e2_build_equal234_candidates_v1.py',satgrid,
                  metadata_dir/'satellite_component_154.npz',metadata_dir/'uav_component_2.npz']
    summary={'status':'candidate_only_not_approved','created_utc':datetime.now(timezone.utc).isoformat(),
        'counts':{u:237 for u in 'ABCD'},'source_quotas':[{'unit':u,'source':s,'quota':n} for u,s,n in QUOTAS],
        'sampling_seed':SAMPLING_SEED,'training_seeds':'separate from sampling; future training seeds not frozen here',
        'sharing':'All models and future training seeds reuse these exact manifests; no re-sampling',
        'strata':list(STRATA),'stratification':'positive pixels within valid pixels per source; source-proportional largest remainder; ties follow stratum order; SHA256(seed|unit|source|stratum) first 8 bytes as deterministic Python Random subseed; sorted filenames; sampling without replacement; empty strata get zero',
        'B_sampling':'all 237 robust tiles retained after removing Satellite100; no replacement or added tiles',
        'allocations':allocations,'validation':stats,'input_checks':'all 948 files paired, present, original SHA256 verified; 512x512 RGB uint8 and binary mask; per-unit name/path/image SHA unique; NoData/positive fractions recomputed and match input audits',
        'nodata':'valid_mask_v1: ignore edge-connected four-neighbour pure black except label-positive pixels; white retained',
        'B_geometry':{'counts_by_component':{'154':234,'156':3},'removed':'Moxitaidi_Satellite100.tif',
            'holdout_counts':{'val':len(holds['val']),'test':len(holds['test']),'buffer':len(holds['buffer'])},
            'min_val_gap_native_px':min(g['min_val_gap_native_px'] for g in geometry.values()),
            'min_test_gap_native_px':min(g['min_test_gap_native_px'] for g in geometry.values()),
            'passes_512':sum(min(g['min_val_gap_native_px'],g['min_test_gap_native_px'])>=512 for g in geometry.values()),
            'passes_544':sum(min(g['min_val_gap_native_px'],g['min_test_gap_native_px'])>=544 for g in geometry.values()),
            'passes_576':sum(min(g['min_val_gap_native_px'],g['min_test_gap_native_px'])>=576 for g in geometry.values()),
            'passes_640':sum(g['passes_512_and_extra128'] for g in geometry.values()),
            'buffer_intersecting_tiles':sum(g['buffer_intersection_count']>0 for g in geometry.values()),
            'buffer_method':'inclusive axis-aligned transformed bounding boxes against buffer tiles; conservative; touching counts as intersection',
            'transform_method':'reuse separately measured 154 and 156 native-coordinate matrices; no registration search or 2x scaling',
            'limitations':'Existing local transformations and sensitivity margins are not global registration error bounds.'},
        'input_sha256':{**prior['input_sha256'],**{str(f.relative_to(ROOT)):sha(f) for f in source_files}},
        'prior_summary_sha256':sha(old238),'output_sha256':output_hashes,
        'limitations':['Candidate manifests only; formal training protocol not frozen.',
                       'Existing NoData rule is label-assisted; white kept; all pixel totals include overlapping tiles.',
                       'No target validation/test/buffer imagery, labels, or model results were read.']}
    with (out/'summary.json').open('x',encoding='utf-8') as f:json.dump(summary,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':summary['status'],'counts':summary['counts'],'B_geometry':summary['B_geometry'],'output':str(out)},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
