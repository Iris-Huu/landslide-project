#!/usr/bin/env python3
"""Audit B154 candidates only; outputs are new files in a new directory.

Run from the repository root with --output-dir PATH. The NoData v1 mask is
an exploratory transfer from UAV, not a validated satellite validity mask.
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import scipy
from rasterio.errors import NotGeoreferencedWarning

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data.nodata_v1 import valid_mask_v1
from src.data_audit.audit_nodata_candidate import find_candidate

MANIFEST = ROOT / 'data/interim/splits/moxitaidi_sat_B_candidates_v1.csv'
GRID = ROOT / 'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv'
UAV = ROOT / 'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
RAW = ROOT / 'data/raw/CAS/Moxitaidi_SAT'


# Re-export for compatibility with historical callers.
from src.data_audit.e2_common import sha, read_csv, coverage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', required=True, type=Path, help='must not exist')
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--new-only-compared-to', type=Path)
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    rows = read_csv(manifest)
    if args.new_only_compared_to:
        previous = {r["filename"] for r in read_csv(args.new_only_compared_to)}
        rows = [r for r in rows if r["filename"] not in previous]
    names = [r['filename'] for r in rows]
    required = {'platform','filename','component','selection_status','buffer_uav_native_pixels','approved_for_training'}
    if not rows or not required.issubset(rows[0]) or len(set(names)) != len(names):
        raise ValueError('manifest missing fields, empty, or duplicate filenames')
    if any(r['platform'] != 'SAT' or not r['selection_status'].startswith('B_candidate_v') or r['approved_for_training'] != 'False' or Path(r['filename']).name != r['filename'] for r in rows):
        raise ValueError('manifest contains unsafe or non-B154/non-candidate rows')
    grid = {r['filename']: r for r in read_csv(GRID)}
    selected_grid = [grid[name] for name in names]
    if any(grid[row['filename']]['component'] != row['component'] for row in rows):
        raise ValueError('Manifest/grid component mismatch')
    if manifest == MANIFEST.resolve() and any(row['component'] != '154' for row in rows):
        raise ValueError('Original B154 manifest scope changed')
    records, missing = [], []
    warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)
    for row in rows:
        name = row['filename']
        paths = {kind: RAW / kind / name for kind in ('img', 'mask')}
        rec = {'filename': name, 'status': 'ok', 'error': ''}
        for kind, path in paths.items():
            rec[kind + '_path'] = str(path.relative_to(ROOT))
            rec[kind + '_sha256'] = sha(path) if path.is_file() else ''
            if not path.is_file():
                missing.append({'filename': name, 'kind': kind, 'path': str(path.relative_to(ROOT))})
        try:
            for kind, path in paths.items():
                if row.get(kind+'_sha256') and rec[kind+'_sha256'] != row[kind+'_sha256']:
                    raise ValueError(f'{kind} differs from candidate hash')
                if not path.is_file():
                    raise FileNotFoundError(f'{kind} missing: {path.relative_to(ROOT)}')
            with rasterio.open(paths['img']) as ds:
                image = ds.read()
            with rasterio.open(paths['mask']) as ds:
                mask = ds.read()
            rec.update(image_shape=str(list(image.shape)), image_dtype=str(image.dtype),
                       mask_shape=str(list(mask.shape)), mask_dtype=str(mask.dtype))
            if image.shape != (3,512,512) or image.dtype != np.uint8:
                raise ValueError(f'image expected (3,512,512) uint8, got {image.shape} {image.dtype}')
            if mask.shape != (1,512,512) or mask.dtype != np.uint8:
                raise ValueError(f'mask expected (1,512,512) uint8, got {mask.shape} {mask.dtype}')
            label = mask[0]
            values = np.unique(label)
            rec['label_values'] = '|'.join(map(str, values.tolist()))
            if not np.isin(values, [0,1]).all():
                raise ValueError(f'invalid labels: {values.tolist()}')
            valid = valid_mask_v1(image, label)
            if not valid.any() or ((~valid) & (label == 1)).any():
                raise ValueError('NoData validity or positive preservation failed')
            suspect = find_candidate(image)
            pos = int(label.sum()); vp = int((label.astype(bool) & valid).sum()); nv = int(valid.sum())
            rec.update(total_pixels=label.size, positive_pixels=pos, full_positive_fraction=pos/label.size,
                       provisional_valid_pixels=nv, provisional_excluded_pixels=label.size-nv,
                       valid_positive_pixels=vp, valid_positive_fraction=vp/nv if nv else '',
                       suspect_black_white_pixels=int(suspect.sum()),
                       suspect_positive_overlap=int((suspect & (label == 1)).sum()))
        except Exception as exc:
            rec['status'] = 'error'
            rec['error'] = f'{type(exc).__name__}: {exc}'
        records.append(rec)
    fields = list(dict.fromkeys(k for rec in records for k in rec))
    with (out/'per_image.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(records)
    with (out/'missing_files.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['filename','kind','path']); writer.writeheader(); writer.writerows(missing)
    good = [r for r in records if r['status'] == 'ok']
    uav = [r for r in read_csv(UAV) if r['split_v1'] == 'train']
    source_files = [manifest, GRID, UAV, Path(__file__), ROOT/'src/data/nodata_v1.py', ROOT/'src/data_audit/audit_nodata_candidate.py']
    summary = {'created_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.version,
        'platform': platform.platform(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'rasterio': rasterio.__version__,
        'input_sha256': {str(p.relative_to(ROOT)): sha(p) for p in source_files},
        'scope': 'Only selected B candidate image/mask files read; no target holdout imagery or labels. Current conservative NoData rule used.',
        'candidate_count': len(rows), 'successful_pairs': len(good), 'failed_pairs': len(rows)-len(good), 'missing_file_count': len(missing),
        'errors': [{'filename':r['filename'],'error':r['error']} for r in records if r['status'] != 'ok'],
        'labels': dict(Counter(r.get('label_values','') for r in good)),
        'pixel_totals': {k: sum(r[k] for r in good) for k in ['total_pixels','positive_pixels','provisional_valid_pixels','provisional_excluded_pixels','valid_positive_pixels','suspect_black_white_pixels','suspect_positive_overlap']},
        'per_image_fraction_quantiles': {k: dict(zip(['min','q25','median','q75','max'], np.quantile([r[k] for r in good if r[k] != ''], [0,.25,.5,.75,1]).tolist())) if any(r[k] != '' for r in good) else None for k in ['full_positive_fraction','valid_positive_fraction']},
        ('coverage_B154' if all(r['component']=='154' for r in rows) else 'coverage_selected_components'): coverage(selected_grid), 'coverage_A_train': coverage(uav),
        'limitations': ['Current NoData rule retains white and positive labels; offline positive retention is label-assisted, not label-free deployment.', 'Black/white edge-connected suspect is diagnostic only.', 'Pixel counts double-count tile overlap; coverage is relative, cross-component location and absolute area unknown.', 'B is not approved for training.']}
    (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({'output':str(out), 'successful':len(good), 'failed':len(rows)-len(good), 'missing':len(missing)}, ensure_ascii=False))

if __name__ == '__main__':
    main()
