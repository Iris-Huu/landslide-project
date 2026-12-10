"""Check of the co-location offsets without the validation / test rows: the UAV mosaic rows >= 82 (grid steps) are
blanked, and SAT components 1, 5 and 10 are matched again at the probe scale (CPU FFT, mask cross-correlation as in the
probe). Component 19 lies entirely in rows >= 83 and is not used by unit B. Writes longxi_probe/probe_masked.json."""
import json

import numpy as np

from longxi_coloc_probe import OUT, comps, mosaic, norm, resize

CUT = 82 * 32  # first blanked row at 1/8 resolution (grid step = 32 px at 1/8)
probe = json.load(open(f'{OUT}/probe.json'))
uav = comps('longxi_uav')[0][1]
U_img, U_msk, U_val = mosaic(uav, 'Longxi_UAV')
U_val = U_val.copy(); U_val[CUT:, :] = False
Um = norm(U_msk, U_val)
sat = dict(comps('longxi_sat')[:4])


def xcorr(U, S):
    H, W = U.shape[0] + S.shape[0], U.shape[1] + S.shape[1]
    H2, W2 = 1 << (H - 1).bit_length(), 1 << (W - 1).bit_length()
    a = np.zeros((H2, W2), np.float32); b = np.zeros((H2, W2), np.float32)
    a[:U.shape[0], :U.shape[1]] = U; b[:S.shape[0], :S.shape[1]] = S
    c = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=(H2, W2))
    k = int(np.argmax(c)); py, px = divmod(k, W2)
    oy = py if py < H2 - S.shape[0] else py - H2
    ox = px if px < W2 - S.shape[1] else px - W2
    return oy, ox


out = {}
for rec in probe['sat']:
    cid = rec['component']
    if cid == 19:
        continue
    s = rec['best_mask']['s']
    S_img, S_msk, S_val = mosaic(sat[cid], 'Longxi_SAT')
    Sm = resize(S_msk, s); Sv = resize(S_val.astype(np.float32), s) > 0.5
    oy, ox = xcorr(Um, norm(Sm, Sv))
    out[cid] = {'scale': s, 'offset_original': rec['offset_yx_div8'], 'offset_masked': [oy, ox],
                'difference_px_div8': [oy - rec['offset_yx_div8'][0], ox - rec['offset_yx_div8'][1]]}
    print(cid, out[cid], flush=True)
json.dump(out, open(f'{OUT}/probe_masked.json', 'w'), indent=1)
