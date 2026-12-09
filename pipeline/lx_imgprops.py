"""Step-1 item 5c: image sharpness for the Longxi scenarios (CPU; reads training-unit tiles and the 90 validation tiles,
never the test rows). Same per-tile measures as imgprops.py (grad, hf) on tiles with >= 95% valid pixels; medians per
unit, per source and for the validation band. Writes lx/imgprops.json."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import lx_common as L

fy, fx = np.meshgrid(np.fft.fftfreq(512), np.fft.fftfreq(512), indexing='ij')
HIGH = np.sqrt(fx ** 2 + fy ** 2) > 0.25
WIN = np.outer(np.hanning(512), np.hanning(512))


def props(image, valid):
    """copied verbatim from imgprops.py (the Moxitaidi X1 table), grey-level measures only"""
    if valid.mean() < 0.95:
        return None
    img = image.astype(np.float64)
    g = img.mean(axis=0)
    inner = valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
    gx = (g[1:-1, 2:] - g[1:-1, :-2]) / 2
    gy = (g[2:, 1:-1] - g[:-2, 1:-1]) / 2
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    spec = np.abs(np.fft.fft2((g - g[valid].mean()) * WIN)) ** 2
    spec[0, 0] = 0
    return {'grad': float((gx ** 2 + gy ** 2)[inner].mean()), 'lapvar': float(lap[inner].var()),
            'hf': float(spec[HIGH].sum() / spec.sum())}

groups = defaultdict(list)
for u in 'ABCD':
    for row in L.unit_rows(u):
        image, label, valid = L.read_tile(row, L.ROOT, 512)
        p = props(image, np.asarray(valid, dtype=bool))
        if p:
            groups[f'unit {u}'].append(p)
            groups[f'source {row["source"]}'].append(p)
for row in L.split_rows('val'):
    image, label, valid = L.read_tile(row, L.ROOT, 512)
    p = props(image, np.asarray(valid, dtype=bool))
    if p:
        groups['Longxi validation band'].append(p)
res = {'rules_sha256': L.sha('step1_rules.md'), 'groups': {}}
for g, rows in sorted(groups.items()):
    res['groups'][g] = {'n': len(rows), **{k: float(np.median([r[k] for r in rows])) for k in ('grad', 'hf', 'lapvar')}}
    print(g, res['groups'][g], flush=True)
Path('lx/imgprops.json').write_text(json.dumps(res, indent=1))
