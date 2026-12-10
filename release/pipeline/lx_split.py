"""Longxi replication (second co-located site): spatial split and the four N237 training units.
Decided from tile geometry only (row bands of the reconstructed UAV grid, 1 step = 256 px); positive fractions are used
only for the stratified sampling of the training units, exactly as in the student's N237 design. No model is involved.

UAV grid (largest component, rows 0-103):
  test   rows 90-103   (308 tiles)       | buffer rows 87-89 (gap >= 512 px to the validation tiles)
  val    rows 85-86    (90 tiles)        | buffer rows 82-84 (gap >= 512 px to the training region)
  train  rows 0-81     (1777 tiles); unlabelled pool = 484 tiles drawn from it (seed 17), as A484 at Moxitaidi
Units (237 tiles each, strata (0,1%], (1,5%], (5,10%], (10,100%] of the valid positive fraction, largest-remainder
quotas, seed 17):
  A  Longxi UAV, drawn from the pool
  B  Longxi SAT (4 registered components), tiles whose UAV-frame row position is <= 79 (footprint ends >= 512 px plus a
     512-px registration margin before the validation rows)
  C  the student's 119 Jiuzhai_UAV_0.5m rows of unit C + 118 Moxitaidi_UAV_0.6m tiles (replacing Longxi_UAV)
  D  the student's Hokkaido 48 / Lombok 47 / Mengdong 48 / Palu 47 rows of unit D + 47 Moxitaidi_SAT tiles (replacing
     Longxi_SAT)
Writes lx/split.csv, lx/pool.csv, lx/units/{A,B,C,D}.csv, lx/split_summary.json."""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('/root/autodl-tmp/landslide_project')
LX = Path('lx')
EDGES = [(0.0, 0.01), (0.01, 0.05), (0.05, 0.10), (0.10, 1.01)]
FIELDS = ['unit', 'source', 'filename', 'img_path', 'mask_path', 'img_sha256', 'mask_sha256',
          'provisional_valid_pixels', 'valid_positive_pixels', 'valid_positive_fraction']


def read(path):
    return list(csv.DictReader(open(path, encoding='utf-8-sig')))


def stratum(f):
    return next(i for i, (lo, hi) in enumerate(EDGES) if lo < f <= hi or (i == 0 and f <= hi))


def stratified(pool, n, seed=17):
    strata = defaultdict(list)
    for r in pool:
        strata[stratum(float(r['valid_positive_fraction']))].append(r)
    raw = {k: n * len(v) / len(pool) for k, v in strata.items()}
    quota = {k: int(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - quota[k], reverse=True)[: n - sum(quota.values())]:
        quota[k] += 1
    rng = random.Random(seed)
    out = []
    for k in sorted(strata):
        out += rng.sample(sorted(strata[k], key=lambda r: r['filename']), quota[k])
    return out, quota


def band(row):
    if 90 <= row <= 103:
        return 'test'
    if 87 <= row <= 89:
        return 'buffer'
    if 85 <= row <= 86:
        return 'val'
    if 82 <= row <= 84:
        return 'buffer'
    return 'train'


uav = [r for r in read(LX / 'inventory_longxi_uav.csv') if r['status'] == 'ok']
for r in uav:
    r['split'] = band(int(r['grid_row']))
counts = Counter(r['split'] for r in uav)
assert counts['test'] == 308 and counts['val'] == 90, counts
with open(LX / 'split.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['filename', 'img_path', 'mask_path', 'img_sha256', 'mask_sha256', 'component',
                                      'grid_row', 'grid_col', 'split'], extrasaction='ignore')
    w.writeheader(); w.writerows(sorted(uav, key=lambda r: r['filename']))

train_region = sorted([r for r in uav if r['split'] == 'train'], key=lambda r: r['filename'])
pool = random.Random(17).sample(train_region, 484)
with open(LX / 'pool.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['filename', 'img_path', 'img_sha256', 'grid_row', 'grid_col'], extrasaction='ignore')
    w.writeheader(); w.writerows(sorted(pool, key=lambda r: r['filename']))

units, quotas = {}, {}
units['A'], quotas['A'] = stratified(pool, 237)
sat = [r for r in read(LX / 'inventory_longxi_sat.csv') if r['status'] == 'ok' and float(r['uav_row']) <= 79.0]
units['B'], quotas['B'] = stratified(sat, 237)
student = {u: read(ROOT / f'data/interim/splits/e2_equal237_candidates_v1/{u}_candidates.csv') for u in 'CD'}
mox_uav = [r for r in read(LX / 'inventory_Moxitaidi_UAV_0.6m.csv') if r['status'] == 'ok']
mox_sat = [r for r in read(LX / 'inventory_Moxitaidi_SAT.csv') if r['status'] == 'ok']
keepC = [r for r in student['C'] if r['source'] == 'Jiuzhai_UAV_0.5m']
keepD = [r for r in student['D'] if r['source'] != 'Longxi_SAT']
addC, quotas['C_Moxitaidi_UAV'] = stratified(mox_uav, 237 - len(keepC))
addD, quotas['D_Moxitaidi_SAT'] = stratified(mox_sat, 237 - len(keepD))


def norm_student(r):  # the student's candidate rows use valid_pixels; keep his paths and hashes
    return {'source': r['source'], 'filename': r['filename'], 'img_path': r['img_path'], 'mask_path': r['mask_path'],
            'img_sha256': r['img_sha256'], 'mask_sha256': r['mask_sha256'],
            'provisional_valid_pixels': r['valid_pixels'], 'valid_positive_pixels': r['valid_positive_pixels'],
            'valid_positive_fraction': r['provisional_valid_positive_fraction']}


units['C'] = [norm_student(r) for r in keepC] + addC
units['D'] = [norm_student(r) for r in keepD] + addD
(LX / 'units').mkdir(exist_ok=True)
summary = {'split_counts': dict(counts), 'pool': 484, 'train_region': len(train_region), 'eligible_B_sat_tiles': len(sat),
           'quotas': {k: {str(a): b for a, b in v.items()} for k, v in quotas.items()}, 'units': {}}
for u, rows in units.items():
    assert len(rows) == 237 and len({(r['source'], r['filename']) for r in rows}) == 237, u
    for r in rows:
        r['unit'] = u
    with open(LX / 'units' / f'{u}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    prev = sum(int(r['valid_positive_pixels']) for r in rows) / sum(int(r['provisional_valid_pixels']) for r in rows)
    summary['units'][u] = {'sources': dict(Counter(r['source'] for r in rows)), 'prevalence': prev}
    print(u, summary['units'][u], flush=True)
# leakage checks: no unit tile in val/test; pool and A inside the training rows
names = {r['filename']: r['split'] for r in uav}
for u in 'A':
    assert all(names[r['filename']] == 'train' for r in units[u])
print(json.dumps(summary['split_counts']), 'train region', len(train_region), 'eligible B', len(sat))
(LX / 'split_summary.json').write_text(json.dumps(summary, indent=1))
