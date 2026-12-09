"""Longxi inventory (no model involved): per-tile validity / positive pixels / SHA-256 for Longxi UAV (component of
the largest grid), the 4 registered Longxi SAT components (with their UAV-frame offsets from the co-location probe),
and all Moxitaidi UAV / SAT tiles (other-site sources for the Longxi target). Writes lx/inventory_*.csv.
Labels are read here only to count positives for stratified sampling (as the student's N237 design does); no split,
threshold or model choice is made from them beyond the stratification."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path('/root/autodl-tmp/landslide_project')
sys.path.insert(0, str(ROOT))
from src.data.nodata_v1 import valid_mask_v1  # noqa: E402

GRID = ROOT / 'data/interim/reconstructed_grids'
OUT = Path('lx'); OUT.mkdir(exist_ok=True)
probe = json.loads(Path('longxi_probe/probe.json').read_text())


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def tile_stats(img_path, mask_path):
    with rasterio.Env(GDAL_PAM_ENABLED='NO'):
        with rasterio.open(img_path) as ds:
            image = ds.read()
        with rasterio.open(mask_path) as ds:
            label = ds.read(1)
    if image.shape != (3, 512, 512) or image.dtype != np.uint8 or label.shape != (512, 512):
        return None
    if not np.isin(label, [0, 1]).all():
        return None
    valid = valid_mask_v1(image, label)
    return int(valid.sum()), int((label.astype(bool) & valid).sum())


def grid_rows(name):
    return list(csv.DictReader(open(GRID / f'{name}_grid_coordinates_v1.csv', encoding='utf-8-sig')))


fields = ['source', 'filename', 'img_path', 'mask_path', 'img_sha256', 'mask_sha256', 'component', 'grid_row',
          'grid_col', 'provisional_valid_pixels', 'valid_positive_pixels', 'valid_positive_fraction', 'status']


def write(name, recs):
    with open(OUT / f'inventory_{name}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields + (['uav_row', 'uav_col'] if 'uav_row' in recs[0] else []))
        w.writeheader(); w.writerows(recs)
    ok = [r for r in recs if r['status'] == 'ok']
    print(name, len(recs), 'ok', len(ok), 'pos>0', sum(int(r['valid_positive_pixels']) > 0 for r in ok), flush=True)


def build(source, subdir, rows, comp_filter=None, extra=None):
    recs = []
    for r in rows:
        if comp_filter is not None and int(r['component']) not in comp_filter:
            continue
        img = ROOT / f'data/raw/CAS/{subdir}/img/{r["filename"]}'
        msk = ROOT / f'data/raw/CAS/{subdir}/mask/{r["filename"]}'
        st = tile_stats(img, msk)
        rec = {'source': source, 'filename': r['filename'], 'img_path': str(img.relative_to(ROOT)),
               'mask_path': str(msk.relative_to(ROOT)), 'img_sha256': sha(img), 'mask_sha256': sha(msk),
               'component': r.get('component', ''), 'grid_row': r.get('grid_row', ''), 'grid_col': r.get('grid_col', ''),
               'provisional_valid_pixels': st[0] if st else 0, 'valid_positive_pixels': st[1] if st else 0,
               'valid_positive_fraction': (st[1] / st[0]) if st and st[0] else 0.0, 'status': 'ok' if st and st[0] > 0 else 'bad'}
        if extra:
            rec.update(extra(r))
        recs.append(rec)
    return recs


# Longxi UAV: the largest reconstructed component
uav = grid_rows('longxi_uav')
from collections import Counter  # noqa: E402
big = Counter(int(r['component']) for r in uav).most_common(1)[0][0]
write('longxi_uav', build('Longxi_UAV', 'Longxi_UAV', uav, {big}))

# Longxi SAT: the 4 registered components; UAV-frame position of each SAT tile (in UAV grid steps, 256 px)
offs = {s['component']: s['offset_yx_div8'] for s in probe['sat']}  # offsets at 1/8 resolution
scale = {s['component']: s['best_mask']['s'] for s in probe['sat']}  # SAT pixel size / UAV pixel size (~1.004)
sat = grid_rows('longxi_sat')
comp_min = {}
for r in sat:
    c = int(r['component'])
    if c in offs:
        rr, cc = int(r['grid_row']), int(r['grid_col'])
        a, b = comp_min.get(c, (rr, cc))
        comp_min[c] = (min(a, rr), min(b, cc))


def sat_pos(r):
    c = int(r['component'])
    r0, c0 = comp_min[c]
    oy, ox = offs[c]
    # tile top-left in the UAV mosaic frame, in UAV grid steps (1 step = 256 px = 32 px at 1/8)
    s = scale[c]
    return {'uav_row': round(((int(r['grid_row']) - r0) * 32 * s + oy) / 32.0, 3),
            'uav_col': round(((int(r['grid_col']) - c0) * 32 * s + ox) / 32.0, 3)}


write('longxi_sat', build('Longxi_SAT', 'Longxi_SAT', sat, set(offs), sat_pos))

# Moxitaidi (other site for the Longxi target): all tiles, no grid needed
for source, subdir in (('Moxitaidi_UAV_0.6m', 'Moxitaidi_UAV_0.6m'), ('Moxitaidi_SAT', 'Moxitaidi_SAT')):
    names = sorted(p.name for p in (ROOT / f'data/raw/CAS/{subdir}/img').glob('*.tif'))
    write(source, build(source, subdir, [{'filename': n} for n in names]))
print('INVENTORY_DONE', flush=True)
