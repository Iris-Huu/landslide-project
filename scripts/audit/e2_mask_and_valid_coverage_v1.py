"""Within-component mask overlap and sparse candidate valid-pixel unions."""
import csv, json, sys, warnings
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from src.data_audit.e2_common import sha, read_csv
from src.data_audit.e2_common import GRIDS
from src.data.nodata_v1 import valid_mask_v1
warnings.filterwarnings('ignore',category=NotGeoreferencedWarning)
OUT=ROOT/'data/interim/audits/e2_mask_and_valid_coverage_v1'
SOURCES=['Jiuzhai_UAV_0.5m','Longxi_UAV','Mengdong','Hokkaido','Palu','Lombok','Longxi_SAT']
@lru_cache(maxsize=128)
def mask(path):
    with rasterio.open(path) as ds: a=ds.read()
    if a.shape != (1,512,512) or a.dtype != np.uint8 or not np.isin(a,[0,1]).all(): raise ValueError(f'invalid mask {path}')
    return a[0]
def overlap(a,b,dr,dc):
    y,x=dr*256,dc*256
    return a[max(y,0):min(512+y,512),max(x,0):min(512+x,512)], b[max(-y,0):min(512-y,512),max(-x,0):min(512-x,512)]
def main():
    import argparse
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output_dir

    OUT.mkdir(parents=True,exist_ok=False)
    inputs=[ROOT/'data/interim/audits/e2_cd_candidate_audit_v1/per_image.csv',ROOT/'data/interim/splits/e2_equal234_candidates_v1/all_candidates.csv',ROOT/'data/interim/audits/e2_candidate_spatial_review_v2/candidate_coordinates.csv']
    audit=read_csv(inputs[0]); lookup={(r['source'],r['filename']):r for r in audit}
    candidates=read_csv(inputs[1]); coords=read_csv(inputs[2]); cmap={(r['source'],r['filename']):r for r in coords}
    assert len(candidates)==936 and all(r['approved_for_training'].lower()=='false' for r in candidates)
    fields=['source','component','filename_a','filename_b','direction','overlap_pixels','different_pixels','error']
    summaries={}
    with (OUT/'mask_pairs.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for source in SOURCES:
            grid=ROOT/GRIDS[source]; inputs.append(grid); rows=read_csv(grid); pos={}
            for r in rows:
                k=(r['component'],int(r['grid_row']),int(r['grid_col']))
                if k in pos: raise ValueError(f'duplicate grid position {source} {k}')
                pos[k]=r['filename']
            counts=Counter()
            for (component,y,x),name in pos.items():
                for dy,dx,direction in [(0,1,'horizontal'),(1,0,'vertical'),(1,1,'diagonal_down'),(1,-1,'diagonal_up')]:
                    other=pos.get((component,y+dy,x+dx))
                    if other is None: continue
                    rec=dict(source=source,component=component,filename_a=name,filename_b=other,direction=direction,overlap_pixels=(512-abs(dy)*256)*(512-abs(dx)*256),different_pixels='',error='')
                    try:
                        a=mask(str(ROOT/lookup[(source,name)]['mask_path'])); b=mask(str(ROOT/lookup[(source,other)]['mask_path']))
                        aa,bb=overlap(a,b,dy,dx); rec['different_pixels']=int(np.count_nonzero(aa!=bb)); counts['conflict_pairs' if rec['different_pixels'] else 'identical_pairs']+=1; counts['different_pixels']+=rec['different_pixels']
                    except Exception as e: rec['error']=f'{type(e).__name__}: {e}'; counts['read_errors']+=1
                    counts['pairs']+=1; writer.writerow(rec)
            summaries[source]=dict(counts); print(source,dict(counts),flush=True); mask.cache_clear()
    # A sparse dictionary of 256px cells avoids giant component bounding boxes.
    groups=defaultdict(list)
    for r in candidates:
        c=cmap[(r['source'],r['filename'])]; assert c['spatial_status']=='existing_relative_grid'
        groups[(r['source'],c['component'])].append((r,int(c['grid_row']),int(c['grid_col'])))
    results=[]
    for (source,component),tiles in sorted(groups.items()):
        cells={}; total_valid=0
        for r,y,x in tiles:
            for kind in ('img','mask'):
                p=ROOT/r[kind+'_path']
                if sha(p)!=r[kind+'_sha256']: raise ValueError(f'input hash mismatch {p}')
            with rasterio.open(ROOT/r['img_path']) as ds: image=ds.read()
            label=mask(str(ROOT/r['mask_path'])); valid=valid_mask_v1(image,label); total_valid+=int(valid.sum())
            for dy in range(2):
                for dx in range(2):
                    key=(y+dy,x+dx); part=valid[dy*256:(dy+1)*256,dx*256:(dx+1)*256]
                    if key not in cells: cells[key]=part.copy()
                    else: cells[key] |= part
        geom=len(cells)*256*256; union=sum(int(a.sum()) for a in cells.values()); total=len(tiles)*512*512
        results.append(dict(source=source,component=component,tiles=len(tiles),tile_pixels=total,tile_valid_pixels=total_valid,geometric_union_pixels=geom,valid_union_pixels=union,geometric_union_over_tile_pixels=geom/total,valid_union_over_geometric_union=union/geom,valid_union_over_tile_valid_pixels=union/total_valid if total_valid else None))
        mask.cache_clear()
    with (OUT/'candidate_coverage_by_component.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0]); w.writeheader(); w.writerows(results)
    source_results=[]
    for source in sorted({r['source'] for r in results}):
        a=[r for r in results if r['source']==source]; t={k:sum(r[k] for r in a) for k in ('tiles','tile_pixels','tile_valid_pixels','geometric_union_pixels','valid_union_pixels')}; t.update(source=source,components=len(a),geometric_union_over_tile_pixels=t['geometric_union_pixels']/t['tile_pixels'],valid_union_over_geometric_union=t['valid_union_pixels']/t['geometric_union_pixels'],valid_union_over_tile_valid_pixels=t['valid_union_pixels']/t['tile_valid_pixels'] if t['tile_valid_pixels'] else None); source_results.append(t)
    with (OUT/'candidate_coverage_by_source.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=source_results[0]); w.writeheader(); w.writerows(source_results)
    sourcefiles=[Path(__file__),ROOT/'src/data/nodata_v1.py',ROOT/'scripts/audit/e2_b_candidate_audit_v1.py',ROOT/'scripts/audit/e2_candidate_spatial_review_v2.py']
    summary={'mask_overlap_sources':summaries,'candidate_tiles':len(candidates),'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in inputs},'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sourcefiles},'output_sha256':{p.name:sha(p) for p in OUT.glob('*.csv')},'limitations':['Within-component geometry only; cross-component overlap unknown.','Mask comparison is separate from image overlap validation.','valid_mask_v1 is provisional and retains positive labels; applicability is unconfirmed.','Group sums are not unique ground coverage, independent sample size, or physical area.','No target validation/test files read; no training approval.']}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__': main()
