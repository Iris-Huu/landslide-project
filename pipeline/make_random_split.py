"""X1 random-split control: shuffle the 555 non-test Moxitaidi UAV tiles (frozen train 484 + val 71, component 2;
buffer, excluded and test tiles are not used), take 444 as a random training area and 111 as random held-out tiles
(seed 17). Writes manifests/random_train237.csv (237 tiles drawn from the 444) and manifests/random_heldout111.csv
with the columns pilot.py --manifest expects. Test tiles are never opened."""
import csv
import hashlib
import random
from pathlib import Path

import numpy as np
import rasterio

import pilot
from src.data.nodata_v1 import valid_mask_v1

rows = [r for r in csv.DictReader(pilot.SPLIT.open(encoding='utf-8-sig')) if r['split_v1'] in ('train', 'val')]
assert len(rows) == 555 and all(r['component'] == '2' for r in rows)
rng = random.Random(17)
rows = sorted(rows, key=lambda r: r['filename'])
rng.shuffle(rows)
train_area, heldout = rows[:444], rows[444:]
chosen = random.Random(17).sample(train_area, 237)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def describe(r):
    img = pilot.UAV_DIR / 'img' / r['filename']
    msk = pilot.UAV_DIR / 'mask' / r['filename']
    with rasterio.open(img) as ds:
        image = ds.read()
    with rasterio.open(msk) as ds:
        label = ds.read(1)
    valid = valid_mask_v1(image, label)
    return {'unit': 'A', 'source': 'Moxitaidi_UAV_0.6m', 'filename': r['filename'],
            'img_path': str(img.relative_to(pilot.ROOT)), 'mask_path': str(msk.relative_to(pilot.ROOT)),
            'img_sha256': sha(img), 'mask_sha256': sha(msk), 'provisional_valid_pixels': int(valid.sum()),
            'valid_positive_pixels': int((valid & (label == 1)).sum()),
            'valid_positive_fraction': float((valid & (label == 1)).sum() / max(valid.sum(), 1)),
            'split_v1_original': r['split_v1']}


Path('manifests').mkdir(exist_ok=True)
for name, part in (('random_train237', chosen), ('random_heldout111', heldout)):
    out = [describe(r) for r in part]
    with open(f'manifests/{name}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    prev = sum(o['valid_positive_pixels'] for o in out) / sum(o['provisional_valid_pixels'] for o in out)
    print(name, len(out), 'prevalence %.4f' % prev, 'from val:', sum(o['split_v1_original'] == 'val' for o in out))
