"""Read-only probe: are Longxi UAV and Longxi SAT tiles from the same ground?

Builds low-resolution mosaics from the student's reconstructed grids (50% overlap,
step 256 px), then searches scale + translation of each large SAT component against
the largest UAV component, using FFT cross-correlation of (a) landslide masks and
(b) image gradient magnitude. Writes only under supervisor_pilot/longxi_probe.
"""
import csv, json, math, os, sys, collections
import numpy as np
import rasterio
import torch
from PIL import Image

ROOT = '/root/autodl-tmp/landslide_project/data'
GRID = ROOT + '/interim/reconstructed_grids'
OUT = '/root/autodl-tmp/supervisor_pilot/longxi_probe'
F = 8          # downsample factor per tile (512 -> 64)
STEP = 256 // F
os.makedirs(OUT, exist_ok=True)


def comps(name):
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(f'{GRID}/{name}_grid_coordinates_v1.csv')):
        by[int(r['component'])].append((r['filename'], int(r['grid_row']), int(r['grid_col'])))
    return sorted(by.items(), key=lambda kv: -len(kv[1]))


def read(path):
    with rasterio.open(path) as src:
        a = src.read()
    return a


def mosaic(items, subdir):
    R = [r for _, r, _ in items]; C = [c for _, _, c in items]
    r0, c0 = min(R), min(C)
    h = (max(R) - r0) * STEP + 512 // F
    w = (max(C) - c0) * STEP + 512 // F
    img = np.zeros((h, w), np.float32); msk = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    for fn, r, c in items:
        a = read(f'{ROOT}/raw/CAS/{subdir}/img/{fn}').astype(np.float32)
        g = a[:3].mean(0) if a.shape[0] >= 3 else a[0]
        m = read(f'{ROOT}/raw/CAS/{subdir}/mask/{fn}')[0].astype(np.float32)
        m = (m > 0).astype(np.float32)
        g = g[:512, :512].reshape(64, F, 64, F).mean((1, 3))
        m = m[:512, :512].reshape(64, F, 64, F).mean((1, 3))
        y, x = (r - r0) * STEP, (c - c0) * STEP
        img[y:y + 64, x:x + 64] += g; msk[y:y + 64, x:x + 64] += m; cnt[y:y + 64, x:x + 64] += 1
    valid = cnt > 0
    img[valid] /= cnt[valid]; msk[valid] /= cnt[valid]
    return img, msk, valid


def grad(img):
    gy, gx = np.gradient(img)
    return np.hypot(gx, gy)


def norm(x, valid):
    y = np.zeros_like(x)
    v = x[valid]
    y[valid] = (v - v.mean()) / (v.std() + 1e-6)
    return y


def resize(x, s, mode=Image.BILINEAR):
    h, w = x.shape
    H, W = max(8, int(round(h * s))), max(8, int(round(w * s)))
    return np.asarray(Image.fromarray(x.astype(np.float32), 'F').resize((W, H), mode))


def xcorr(U, S):
    """Full cross-correlation of U (big) with S (template) via FFT on GPU; returns map, offsets."""
    H = U.shape[0] + S.shape[0]; W = U.shape[1] + S.shape[1]
    H2, W2 = 1 << (H - 1).bit_length(), 1 << (W - 1).bit_length()
    u = torch.zeros(H2, W2, device='cuda'); s = torch.zeros(H2, W2, device='cuda')
    u[:U.shape[0], :U.shape[1]] = torch.from_numpy(U).cuda()
    s[:S.shape[0], :S.shape[1]] = torch.from_numpy(S).cuda()
    c = torch.fft.irfft2(torch.fft.rfft2(u) * torch.conj(torch.fft.rfft2(s)), s=(H2, W2))
    return c.cpu().numpy()


def peak_stats(c, S_shape, U_shape, excl=12):
    # restrict to shifts where template overlaps at least half of itself
    c = c.copy()
    flat = np.argmax(c)
    py, px = np.unravel_index(flat, c.shape)
    pk = c[py, px]
    m = np.ones_like(c, bool)
    m[max(0, py - excl):py + excl, max(0, px - excl):px + excl] = False
    side = c[m]
    psr = (pk - side.mean()) / (side.std() + 1e-9)
    second = side.max()
    return float(pk), float(psr), float(pk / (second + 1e-9)), int(py), int(px)


def main():
    uav = comps('longxi_uav')[0][1]
    U_img, U_msk, U_val = mosaic(uav, 'Longxi_UAV')
    Ug = norm(grad(U_img), U_val); Um = norm(U_msk, U_val)
    Image.fromarray((np.clip(U_img, 0, 255)).astype(np.uint8)).save(f'{OUT}/uav_comp_mosaic.png')
    out = {'uav_component_tiles': len(uav), 'uav_mosaic_shape_div8': list(U_img.shape),
           'uav_mask_fraction': float(U_msk[U_val].mean()), 'sat': []}
    scales = np.exp(np.linspace(math.log(0.25), math.log(6.0), 49))
    for cid, items in comps('longxi_sat')[:4]:
        S_img, S_msk, S_val = mosaic(items, 'Longxi_SAT')
        Image.fromarray((np.clip(S_img, 0, 255)).astype(np.uint8)).save(f'{OUT}/sat_comp{cid}_mosaic.png')
        rec = {'component': cid, 'tiles': len(items), 'shape_div8': list(S_img.shape),
               'mask_fraction': float(S_msk[S_val].mean()), 'by_scale': []}
        for s in scales:
            Si = resize(S_img, s); Sm = resize(S_msk, s)
            Sv = resize(S_val.astype(np.float32), s, Image.NEAREST) > 0.5
            if Si.shape[0] > U_img.shape[0] * 1.5 or Si.shape[1] > U_img.shape[1] * 1.5:
                continue
            Sg = norm(grad(Si), Sv); Smn = norm(Sm, Sv)
            cg = xcorr(Ug, Sg) / max(1, Sv.sum()); cm = xcorr(Um, Smn) / max(1, Sv.sum())
            g = peak_stats(cg, Sg.shape, Ug.shape); m = peak_stats(cm, Smn.shape, Um.shape)
            rec['by_scale'].append({'s': round(float(s), 4), 'grad_peak': round(g[0], 4), 'grad_psr': round(g[1], 2),
                                    'grad_ratio2': round(g[2], 3), 'grad_yx': g[3:], 'mask_peak': round(m[0], 4),
                                    'mask_psr': round(m[1], 2), 'mask_ratio2': round(m[2], 3), 'mask_yx': m[3:]})
        best_g = max(rec['by_scale'], key=lambda d: d['grad_psr'])
        best_m = max(rec['by_scale'], key=lambda d: d['mask_psr'])
        rec['best_grad'] = best_g; rec['best_mask'] = best_m
        # mask IoU at the best mask alignment (shift is circular index of top-left of template in U)
        s = best_m['s']; py, px = best_m['mask_yx']
        Sm = resize(S_msk, s) > 0.5; Sv = resize(S_val.astype(np.float32), s, Image.NEAREST) > 0.5
        H2 = 1 << (U_img.shape[0] + Sm.shape[0] - 1).bit_length(); W2 = 1 << (U_img.shape[1] + Sm.shape[1] - 1).bit_length()
        oy = py if py < H2 - Sm.shape[0] else py - H2
        ox = px if px < W2 - Sm.shape[1] else px - W2
        y0, x0 = max(0, oy), max(0, ox)
        y1, x1 = min(U_img.shape[0], oy + Sm.shape[0]), min(U_img.shape[1], ox + Sm.shape[1])
        if y1 > y0 and x1 > x0:
            u = U_msk[y0:y1, x0:x1] > 0.5; uv = U_val[y0:y1, x0:x1]
            sm = Sm[y0 - oy:y1 - oy, x0 - ox:x1 - ox]; sv = Sv[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
            both = uv & sv
            inter = (u & sm & both).sum(); uni = ((u | sm) & both).sum()
            rec['mask_iou_at_best'] = float(inter / max(1, uni)); rec['overlap_px_div8'] = int(both.sum())
            rec['offset_yx_div8'] = [int(oy), int(ox)]
        out['sat'].append({k: v for k, v in rec.items() if k != 'by_scale'})
        out['sat'][-1]['scale_curve'] = [(d['s'], d['grad_psr'], d['mask_psr']) for d in rec['by_scale']]
        print(json.dumps(out['sat'][-1]['best_grad']), json.dumps(out['sat'][-1]['best_mask']),
              out['sat'][-1].get('mask_iou_at_best'), flush=True)
    json.dump(out, open(f'{OUT}/probe.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
