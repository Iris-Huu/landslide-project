"""A/B label agreement (training regions only; no test tile is read): how well the SAT labels of the B tiles agree with
the UAV labels of the same ground. Moxitaidi: SAT components 154/156 aligned to the UAV component-2 mosaic by a
translation-only search at scale 1.0 (the student's registration gives native scale 0.9996); Longxi: B tiles placed with
the co-location probe offsets. At 1/4 resolution: pooled IoU of the two label masks over pixels valid in both, inside the
B-tile footprints, plus both positive fractions there. Writes ab_agreement.json."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch

ROOT = Path('/root/autodl-tmp/landslide_project')
sys.path.insert(0, str(ROOT))
from src.data.nodata_v1 import valid_mask_v1  # noqa: E402

F, T = 4, 128          # downsample factor, tile side at 1/4
STEP = 256 // F        # grid step at 1/4
DEV = 'cuda:0'


def read(subdir, fn):
    with rasterio.Env(GDAL_PAM_ENABLED='NO'):
        with rasterio.open(ROOT / f'data/raw/CAS/{subdir}/img/{fn}') as ds:
            img = ds.read()
        with rasterio.open(ROOT / f'data/raw/CAS/{subdir}/mask/{fn}') as ds:
            lab = ds.read(1)
    val = valid_mask_v1(img, lab)
    pool = lambda a: a[:512, :512].reshape(T, F, T, F).mean((1, 3))  # noqa: E731
    return pool(img.astype(np.float32).mean(0)), pool(lab.astype(np.float32)), pool(val.astype(np.float32)) > 0.5


def mosaic(items, subdir):
    R = [r for _, r, _ in items]; C = [c for _, _, c in items]
    r0, c0 = min(R), min(C)
    h, w = (max(R) - r0) * STEP + T, (max(C) - c0) * STEP + T
    g = np.zeros((h, w), np.float32); m = np.zeros((h, w), np.float32); n = np.zeros((h, w), np.float32)
    tiles = {}
    for fn, r, c in items:
        gi, mi, vi = read(subdir, fn)
        y, x = (r - r0) * STEP, (c - c0) * STEP
        g[y:y + T, x:x + T] += gi * vi; m[y:y + T, x:x + T] += mi * vi; n[y:y + T, x:x + T] += vi
        tiles[fn] = (y, x, mi, vi)
    v = n > 0
    g[v] /= n[v]; m[v] /= n[v]
    return g, m, v, tiles, (r0, c0)


def ncc_offset(U, Uv, S, Sv):
    """translation of S's top-left in U maximising the masked correlation of zero-mean normalised images."""
    def z(a, v):
        b = np.zeros_like(a); b[v] = (a[v] - a[v].mean()) / (a[v].std() + 1e-6); return b
    H, W = U.shape[0] + S.shape[0], U.shape[1] + S.shape[1]
    H2, W2 = 1 << (H - 1).bit_length(), 1 << (W - 1).bit_length()

    def xc(a, b):
        A = torch.zeros(H2, W2, device=DEV); B = torch.zeros(H2, W2, device=DEV)
        A[:a.shape[0], :a.shape[1]] = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(DEV)
        B[:b.shape[0], :b.shape[1]] = torch.from_numpy(np.ascontiguousarray(b, dtype=np.float32)).to(DEV)
        return torch.fft.irfft2(torch.fft.rfft2(A) * torch.conj(torch.fft.rfft2(B)), s=(H2, W2))
    num = xc(z(U, Uv), z(S, Sv)); ov = xc(Uv.astype(np.float32), Sv.astype(np.float32))
    score = torch.where(ov > 0.3 * Sv.sum(), num / ov.clamp(min=1), torch.full_like(num, -1.0))
    k = int(torch.argmax(score)); py, px = divmod(k, W2)
    oy = py if py < H2 - S.shape[0] else py - H2
    ox = px if px < W2 - S.shape[1] else px - W2
    return oy, ox, float(score.max())


def agreement(U_m, U_v, placed):
    inter = union = up = sp = nn = 0
    for y, x, mi, vi in placed:
        y0, x0, y1, x1 = max(0, y), max(0, x), min(U_m.shape[0], y + T), min(U_m.shape[1], x + T)
        if y1 <= y0 or x1 <= x0:
            continue
        um = U_m[y0:y1, x0:x1] > 0.5; uv = U_v[y0:y1, x0:x1]
        sm = mi[y0 - y:y1 - y, x0 - x:x1 - x] > 0.5; sv = vi[y0 - y:y1 - y, x0 - x:x1 - x]
        b = uv & sv
        inter += int((um & sm & b).sum()); union += int(((um | sm) & b).sum())
        up += int((um & b).sum()); sp += int((sm & b).sum()); nn += int(b.sum())
    return {'iou': inter / max(union, 1), 'uav_positive_fraction': up / max(nn, 1), 'sat_positive_fraction': sp / max(nn, 1),
            'overlap_pixels_quarter_res': nn, 'tiles': len(placed)}


out = {}
# Moxitaidi
split = list(csv.DictReader(open(ROOT / 'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv', encoding='utf-8-sig')))
uitems = [(r['filename'], int(r['grid_row']), int(r['grid_col'])) for r in split if r['component'] == '2']
U_g, U_m, U_v, _, (ur0, uc0) = mosaic(uitems, 'Moxitaidi_UAV_0.6m')
sgrid = list(csv.DictReader(open(ROOT / 'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv', encoding='utf-8-sig')))
btiles = {r['filename'] for r in csv.DictReader(open(ROOT / 'data/interim/splits/e2_equal237_candidates_v1/B_candidates.csv', encoding='utf-8-sig'))}
placed, comps = [], {}
for comp in ('154', '156'):
    items = [(r['filename'], int(r['grid_row']), int(r['grid_col'])) for r in sgrid if r['component'] == comp]
    S_g, S_m, S_v, tiles, _ = mosaic(items, 'Moxitaidi_SAT')
    oy, ox, sc = ncc_offset(U_g, U_v, S_g, S_v)
    mo, mx_, msc = ncc_offset(U_m, U_v, S_m, S_v)
    comps[comp] = {'offset_image': [oy, ox], 'score_image': sc, 'offset_mask': [mo, mx_], 'score_mask': msc, 'tiles': len(items)}
    placed += [(oy + y, ox + x, mi, vi) for fn, (y, x, mi, vi) in tiles.items() if fn in btiles]
out['Moxitaidi'] = {'components': comps, 'B_tiles_placed': len(placed), **agreement(U_m, U_v, placed)}
print('Moxitaidi', json.dumps(out['Moxitaidi']), flush=True)
# Longxi (B' tiles placed with the probe offsets; uav_row / uav_col are in grid steps)
lg = list(csv.DictReader(open(ROOT / 'data/interim/reconstructed_grids/longxi_uav_grid_coordinates_v1.csv', encoding='utf-8-sig')))
from collections import Counter  # noqa: E402
big = Counter(r['component'] for r in lg).most_common(1)[0][0]
U_g, U_m, U_v, _, (lr0, lc0) = mosaic([(r['filename'], int(r['grid_row']), int(r['grid_col'])) for r in lg if r['component'] == big], 'Longxi_UAV')
inv = {r['filename']: r for r in csv.DictReader(open('lx/inventory_longxi_sat.csv', encoding='utf-8'))}
bl = [r['filename'] for r in csv.DictReader(open('lx/units/B.csv', encoding='utf-8'))]
placed = []
for fn in bl:
    gi, mi, vi = read('Longxi_SAT', fn)
    y = int(round((float(inv[fn]['uav_row']) - lr0) * STEP)); x = int(round((float(inv[fn]['uav_col']) - lc0) * STEP))
    placed.append((y, x, mi, vi))
out['Longxi'] = {'B_tiles_placed': len(placed), **agreement(U_m, U_v, placed)}
print('Longxi', json.dumps(out['Longxi']), flush=True)
Path('ab_agreement.json').write_text(json.dumps(out, indent=1))
