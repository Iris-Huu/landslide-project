#!/usr/bin/env python3
"""Inventory E2 source ZIP directory entries and existing extracted filenames; no pixels read."""
import csv
import hashlib
import json
import platform
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAS = ROOT / 'data/raw/CAS'
SOURCES = [
 ('A','Moxitaidi (UAV-0.6m).zip','Moxitaidi_UAV_0.6m','data/interim/reconstructed_grids/uav_grid_coordinates_v2.csv'),
 ('B','Moxitaidi (SAT).zip','Moxitaidi_SAT','data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv'),
 ('C','Jiuzhai valley (UAV-0.5m).zip','Jiuzhai_UAV_0.5m','data/interim/reconstructed_grids/jiuzhai_uav_05_grid_coordinates_v1.csv'),
 ('C','Longxi River（UAV）.zip','Longxi_UAV','data/interim/reconstructed_grids/longxi_uav_grid_coordinates_v1.csv'),
 ('D','Mengdong Township.zip',None,None), ('D','Hokkaido Iburi-Tobu.zip',None,None),
 ('D','palu.zip',None,None), ('D','Lombok.zip',None,None),
 ('D','Longxi River(SAT).zip','Longxi_SAT','data/interim/reconstructed_grids/longxi_sat_grid_coordinates_v1.csv')]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new output JSON path')
    args = parser.parse_args()
    output=args.output; entries=[]; missing=[]
    for unit,archive,folder,grid in SOURCES:
        path=CAS/archive
        result={'unit':unit,'archive':str(path.relative_to(ROOT)),'archive_exists':path.is_file(), 'archive_zip_directory_only':True,'extracted_folder':folder,'training_eligibility':'not established' if unit!='A' else '484 train under existing A UAV protocol; not E2 approved'}
        if not path.is_file(): missing.append(str(path.relative_to(ROOT)))
        else:
            with zipfile.ZipFile(path) as z:
                members=[x for x in z.namelist() if not x.endswith('/') and x.lower().endswith(('.tif','.tiff'))]
                counts=Counter(Path(x.replace('\\','/')).parts[-2].lower() for x in members if len(Path(x.replace('\\','/')).parts)>1)
                result.update(archive_bytes=path.stat().st_size, zip_tiff_folder_counts=dict(counts))
        if folder:
            dirs={kind:CAS/folder/kind for kind in ('img','mask')}
            sets={kind:{p.name for p in d.glob('*.tif')} for kind,d in dirs.items()}
            result['extracted']={'image_count':len(sets['img']),'mask_count':len(sets['mask']), 'paired_by_filename':len(sets['img']&sets['mask']), 'images_without_mask':sorted(sets['img']-sets['mask']), 'masks_without_image':sorted(sets['mask']-sets['img'])}
        if grid:
            gp=ROOT/grid
            with gp.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
            sizes=Counter(r['component'] for r in rows)
            result['relative_grid']={'path':grid,'sha256':sha(gp),'rows':len(rows),'component_count':len(sizes),'largest_sizes':sorted(sizes.values(),reverse=True)[:10]}
        entries.append(result)
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'host':platform.node(), 'code_sha256':sha(Path(__file__)),'sources':entries,'missing_archives':missing,'limitations':['ZIP entry counts and filename pairing do not establish pixel readability, georeferencing, spatial independence or training eligibility.','ZIP CRC results are historical; this run reads only central directory.','C/D source location relative to Moxitaidi and cross-source leakage require documented verification.']}
    with output.open('x',encoding='utf-8') as f: json.dump(report,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps({'sources':len(entries),'missing_archives':len(missing)},ensure_ascii=False))
if __name__=='__main__': main()
