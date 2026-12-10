"""Longxi replication (second co-located site): shared paths, datasets and helpers. Every definition mirrors the
Moxitaidi formal scripts (pilot.py, formal_common.py, formal_test_eval.py); only the target site and its split change."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch

ROOT = Path('/root/autodl-tmp/landslide_project')
sys.path.insert(0, str(ROOT))
from src.data.geometric_augmentation import apply_geometry, sample_geometry  # noqa: E402
from src.data.inference_validity import inference_valid_mask  # noqa: E402
from src.data.preprocessing import IMAGENET, preprocess_rgb_uint8  # noqa: E402
from src.metrics.checkpoint_evaluation import read_tile  # noqa: E402

HERE = Path('/root/autodl-tmp/supervisor_pilot')
LX = HERE / 'lx'
SPLIT = LX / 'split.csv'
POOL = LX / 'pool.csv'
UNIT_CSV = {u: LX / 'units' / f'{u}.csv' for u in 'ABCD'}
CFG = {'deeplab': json.loads((ROOT / 'configs/protocols/current/e2_n237_deeplab_formal_v1.json').read_text()),
       'segformer': json.loads((ROOT / 'configs/protocols/current/e2_n237_segformer_formal_v1.json').read_text())}
PROF = {a: json.loads((ROOT / c['pretrained_profile']).read_text()) for a, c in CFG.items()}
for _a in PROF:  # both profiles normalise exactly like IMAGENET (used for every evaluation pass)
    assert [PROF[_a]['preprocessing'][k] for k in ('mean', 'std')] == [IMAGENET[k] for k in ('mean', 'std')]
SEEDS_FT = (17, 42, 123, 1, 2, 3, 4, 5, 6, 7)  # DeepLab and SegFormer: 10 seeds each
SEEDS_DINO = (17, 42, 123)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def rows_of(path):
    return list(csv.DictReader(open(path, encoding='utf-8')))


def unit_rows(u):
    rows = rows_of(UNIT_CSV[u])
    if len(rows) != 237:
        raise SystemExit('unit size')
    return rows


def unit_prior(u):
    rows = unit_rows(u)
    return sum(int(r['valid_positive_pixels']) for r in rows) / sum(int(r['provisional_valid_pixels']) for r in rows)


def split_rows(split):
    rows = sorted([r for r in rows_of(SPLIT) if r['split'] == split], key=lambda r: r['filename'])
    if len(rows) != {'test': 308, 'val': 90}[split]:
        raise SystemExit('unexpected split rows')
    return rows


def val_halves(rows):
    cols = sorted(int(r['grid_col']) for r in rows)
    median = cols[len(cols) // 2]
    return {r['filename']: int(int(r['grid_col']) >= median) for r in rows}


class TrainSet(torch.utils.data.Dataset):
    """One N237 unit, the student's augmentation (sample_geometry) and normalisation."""

    def __init__(self, unit, seed, preprocessing):
        self.rows, self.seed, self.epoch, self.pre = unit_rows(unit), seed, 1, preprocessing

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, i):
        image, label, valid = read_tile(self.rows[i], ROOT, 512)
        image, label, valid = apply_geometry(image, label, valid, *sample_geometry(self.seed, self.epoch, i))
        image = preprocess_rgb_uint8(image.copy(), self.pre)
        return (torch.from_numpy(image.copy()), torch.from_numpy(label.copy()).unsqueeze(0).float(),
                torch.from_numpy(valid.copy()).unsqueeze(0))


class LabelledTiles(torch.utils.data.Dataset):
    """Validation tiles (labels + NoData validity); raw=True returns RGB/255 for the DINO encoder."""

    def __init__(self, rows, raw=False):
        self.rows, self.raw = rows, raw

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image, label, valid = read_tile(self.rows[i], ROOT, 512)
        x = image.astype(np.float32) / np.float32(255) if self.raw else preprocess_rgb_uint8(image.copy(), IMAGENET)
        return (torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(label.copy()),
                torch.from_numpy(np.asarray(valid, dtype=bool).copy()))


class PoolTiles(torch.utils.data.Dataset):
    """Unlabelled target pool (484 Longxi UAV training-region tiles): image + label-free validity; labels never read."""

    def __init__(self, raw=False):
        self.rows, self.raw = rows_of(POOL), raw
        if len(self.rows) != 484:
            raise SystemExit('pool size')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        path = ROOT / r['img_path']
        if sha(path) != r['img_sha256']:
            raise SystemExit('pool image hash mismatch')
        with rasterio.Env(GDAL_PAM_ENABLED='NO'):
            with rasterio.open(path) as ds:
                rgb = ds.read()
        valid = inference_valid_mask(rgb)
        x = rgb.astype(np.float32) / np.float32(255) if self.raw else preprocess_rgb_uint8(rgb.copy(), IMAGENET)
        return {'image': torch.from_numpy(np.ascontiguousarray(x)), 'valid': torch.from_numpy(np.asarray(valid, bool)).unsqueeze(0)}
