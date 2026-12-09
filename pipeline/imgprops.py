"""X1 image properties (CPU only): sharpness and radiometry of the N237 training units, per source, and of the
71 validation tiles. Reads training tiles and validation tiles only; the 149 test tiles are never opened.
Per tile, on the grey image (mean of RGB) restricted to tiles with >=95% valid pixels:
  grad   : mean squared central-difference gradient over valid interior pixels
  lapvar : variance of the 4-neighbour Laplacian over valid interior pixels
  hf     : share of spectral power above 0.25 cycles/pixel (Hann-windowed FFT, DC removed)
  mean_r/g/b, std_r/g/b : band statistics over valid pixels (0-255)
Reports medians per group.
usage: python imgprops.py runs/imgprops.json"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot  # noqa: E402
import src.data.uav_formal_v1 as F  # noqa: E402
from src.data.e2_training_v1 import E2TrainingDataset  # noqa: E402
from src.data.preprocessing import IMAGENET  # noqa: E402
from src.metrics.checkpoint_evaluation import read_tile  # noqa: E402

out = Path(sys.argv[1])
if out.exists():
    raise SystemExit('output exists')
fy, fx = np.meshgrid(np.fft.fftfreq(512), np.fft.fftfreq(512), indexing='ij')
HIGH = np.sqrt(fx ** 2 + fy ** 2) > 0.25
WIN = np.outer(np.hanning(512), np.hanning(512))


def props(image, valid):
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
    r = {'grad': float((gx ** 2 + gy ** 2)[inner].mean()), 'lapvar': float(lap[inner].var()),
         'hf': float(spec[HIGH].sum() / spec.sum())}
    for i, b in enumerate('rgb'):
        v = img[i][valid]
        r['mean_' + b] = float(v.mean())
        r['std_' + b] = float(v.std())
    return r


groups = defaultdict(list)
for unit in 'ABCD':
    rows = E2TrainingDataset(pilot.REGISTRY, unit, IMAGENET, None, 17).rows
    for row in rows:
        image, label, valid = read_tile(row, pilot.ROOT, 512)
        p = props(image, np.asarray(valid, dtype=bool))
        if p:
            groups[f'unit {unit}'].append(p)
            if unit in 'CD':
                groups[f'source {row["source"]}'].append(p)
val = F.FormalUAVDataset(pilot.SPLIT, pilot.UAV_DIR, 'val', IMAGENET)
for s in val.samples:
    item = F.read_sample(s, val.data_dir)
    raw = np.rint(item['image'] * np.float32(255)).astype(np.uint8)
    p = props(raw, F.valid_mask_v1(raw, item['mask']))
    if p:
        groups['validation (Moxitaidi UAV)'].append(p)
summary = {}
for k in sorted(groups):
    rs = groups[k]
    summary[k] = {'n_tiles': len(rs), **{m: float(np.median([x[m] for x in rs])) for m in rs[0]}}
    s = summary[k]
    print(f"{k:34s} n={s['n_tiles']:4d} grad={s['grad']:8.1f} lapvar={s['lapvar']:8.1f} hf={s['hf']:.4f} "
          f"mean=({s['mean_r']:.0f},{s['mean_g']:.0f},{s['mean_b']:.0f}) std=({s['std_r']:.0f},{s['std_g']:.0f},{s['std_b']:.0f})", flush=True)
out.write_text(json.dumps(summary, indent=1))
print('done', out, flush=True)
