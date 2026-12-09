"""Visual check of the Longxi probe: UAV crop | SAT component | mask overlay (red UAV, green SAT).
Also image NCC at the found offset vs. 200 random offsets of the same overlap size."""
import json, sys
import numpy as np
from PIL import Image
sys.path.insert(0, '/root/autodl-tmp/supervisor_pilot')
from longxi_coloc_probe import comps, mosaic, resize, OUT

probe = json.load(open(f'{OUT}/probe.json'))
uav = comps('longxi_uav')[0][1]
U_img, U_msk, U_val = mosaic(uav, 'Longxi_UAV')
sat = dict(comps('longxi_sat')[:4])
rng = np.random.default_rng(0)
report = []
for rec in probe['sat']:
    cid = rec['component']; s = rec['best_mask']['s']; oy, ox = rec['offset_yx_div8']
    S_img, S_msk, S_val = mosaic(sat[cid], 'Longxi_SAT')
    Si = resize(S_img, s); Sm = resize(S_msk, s); Sv = resize(S_val.astype(np.float32), s) > 0.5
    y0, x0 = max(0, oy), max(0, ox)
    y1, x1 = min(U_img.shape[0], oy + Si.shape[0]), min(U_img.shape[1], ox + Si.shape[1])
    u = U_img[y0:y1, x0:x1]; uv = U_val[y0:y1, x0:x1]
    si = Si[y0 - oy:y1 - oy, x0 - ox:x1 - ox]; sv = Sv[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    both = uv & sv

    def ncc(a, b, m):
        a = a[m]; b = b[m]
        if a.size < 100:
            return float('nan')
        a = (a - a.mean()) / (a.std() + 1e-6); b = (b - b.mean()) / (b.std() + 1e-6)
        return float((a * b).mean())

    def gradm(x):
        gy, gx = np.gradient(x)
        return np.hypot(gx, gy)
    found = ncc(u, si, both)
    found_g = ncc(gradm(u), gradm(si), both)
    rand = []
    H, W = si.shape
    for _ in range(200):
        ry = rng.integers(0, max(1, U_img.shape[0] - H)); rx = rng.integers(0, max(1, U_img.shape[1] - W))
        uu = U_img[ry:ry + H, rx:rx + W]; vv = U_val[ry:ry + H, rx:rx + W]
        if uu.shape != si.shape:
            continue
        rand.append(ncc(uu, si, vv & sv))
    rand = np.array([r for r in rand if np.isfinite(r)])
    report.append({'component': cid, 'scale': s, 'offset_div8': [oy, ox], 'overlap_px_div8': int(both.sum()),
                   'img_ncc_found': round(found, 3), 'grad_ncc_found': round(found_g, 3),
                   'img_ncc_random_p95': round(float(np.percentile(rand, 95)), 3) if rand.size else None,
                   'img_ncc_random_max': round(float(rand.max()), 3) if rand.size else None,
                   'mask_iou': rec.get('mask_iou_at_best')})
    # side-by-side picture
    def to8(x):
        lo, hi = np.percentile(x[np.isfinite(x)], [1, 99])
        return (np.clip((x - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
    a = to8(np.where(uv, u, 0)); b = to8(np.where(sv, si, 0))
    ov = np.zeros(u.shape + (3,), np.uint8)
    ov[..., 0] = (U_msk[y0:y1, x0:x1] > 0.5) * 255
    ov[..., 1] = (Sm[y0 - oy:y1 - oy, x0 - ox:x1 - ox] > 0.5) * 255
    gap = np.full((u.shape[0], 8), 255, np.uint8)
    rgb = np.concatenate([np.stack([a] * 3, -1), np.stack([gap] * 3, -1), np.stack([b] * 3, -1),
                          np.stack([gap] * 3, -1), ov], 1)
    Image.fromarray(rgb).save(f'{OUT}/check_comp{cid}.png')
json.dump(report, open(f'{OUT}/check.json', 'w'), indent=1)
print(json.dumps(report, indent=1))
