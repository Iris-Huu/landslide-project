"""Source held-out predicted positives (plan v3; replaces the in-sample check) and the A484 three-level table.
No test tile is read.
Held-out tiles: tiles of each unit's own sources that are not among its 237 training tiles.
  A: the other 247 tiles of the A484 Moxitaidi UAV training pool (labels read here for this diagnostic only; the
     threshold rules never used them);
  B: none exist (all 237 robust Moxitaidi satellite tiles are in B), so B is reported in-sample;
  C, D: status-ok, positive-containing tiles of the same CAS sources, seeded sample (17) of at most 60 per source.
Models: E2_DL (10 seeds) and E2_SF (3 seeds), own unit only; tile-level pooled metrics (pilot.evaluate).
A484 (the student's 3 DeepLab models trained on all 484 A tiles): in-sample IoU on the 484 tiles and validation IoU.
usage: python src_heldout.py formal/src_heldout.json"""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import torch

import pilot
import formal_common as FC
from src.data.e2_training_v1 import E2TrainingDataset
from src.data.preprocessing import IMAGENET, preprocess_rgb_uint8
from src.metrics.checkpoint_evaluation import read_tile
import src.data.uav_formal_v1 as UF

ROOT = pilot.ROOT
DEV = 'cuda:0'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class Rows(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image, label, valid = read_tile(self.rows[i], ROOT, 512)
        return (torch.from_numpy(preprocess_rgb_uint8(image.copy(), IMAGENET).copy()),
                torch.from_numpy(label.copy()).unsqueeze(0).float(), torch.from_numpy(valid.copy()).unsqueeze(0))


KEYS = ('iou@0.5', 'ap', 'pred_pos_frac@0.5', 'true_pos_frac', 'oracle_iou')


def run(model, rows, prior):
    names = [str(i) for i in range(len(rows))]
    loader = torch.utils.data.DataLoader(Rows(rows), batch_size=8, shuffle=False, num_workers=4)
    r = pilot.evaluate(model, loader, names, {n: 0 for n in names}, DEV, prior)
    return {k: r[k] for k in KEYS}


unit_rows = {u: E2TrainingDataset(pilot.REGISTRY, u, IMAGENET, None, 17).rows for u in 'ABCD'}
used = {u: {(r['source'], r['filename']) for r in unit_rows[u]} for u in 'ABCD'}
a484 = list(csv.DictReader(open(ROOT / 'data/interim/splits/e3_d237_a484_unlabeled_v1/target_train_images.csv', encoding='utf-8-sig')))
a484_rows = []
for r in a484:
    mp = 'data/raw/CAS/Moxitaidi_UAV_0.6m/mask/' + r['filename']
    a484_rows.append({'source': 'Moxitaidi_UAV_0.6m', 'filename': r['filename'], 'img_path': r['img_path'],
                      'img_sha256': r['img_sha256'], 'mask_path': mp, 'mask_sha256': sha(ROOT / mp)})
held = {'A': [r for r in a484_rows if ('Moxitaidi_UAV_0.6m', r['filename']) not in used['A']], 'B': unit_rows['B']}
audit = list(csv.DictReader(open(ROOT / 'data/interim/audits/e2_cd_candidate_audit_v1/per_image.csv', encoding='utf-8-sig')))
by_src = {}
for u in 'CD':
    rows = []
    for s in sorted({r['source'] for r in unit_rows[u]}):
        pool = sorted([r for r in audit if r['source'] == s and r['status'] == 'ok' and float(r['valid_positive_fraction']) > 0
                       and (s, r['filename']) not in used[u]], key=lambda r: r['filename'])
        pick = random.Random(17).sample(pool, min(60, len(pool)))
        by_src[s] = pick
        rows += pick
    held[u] = rows
res = {'n_tiles': {u: len(v) for u, v in held.items()}, 'n_tiles_per_source': {s: len(v) for s, v in by_src.items()},
       'B_note': 'B has no held-out tiles; in-sample', 'models': {}, 'A484': {}}
print(res['n_tiles'], res['n_tiles_per_source'], flush=True)
models = json.loads(Path('formal/models.json').read_text())
for m in [m for m in models if m['family'] in ('E2_DL', 'E2_SF')]:
    model = FC.load_dl_sf(m, DEV)
    rec = {'unit': m['unit'], 'family': m['family'], 'seed': m['seed'], 'pooled': run(model, held[m['unit']], m['source_prior'])}
    if m['unit'] in 'CD':
        rec['per_source'] = {s: run(model, by_src[s], m['source_prior']) for s in sorted({r['source'] for r in unit_rows[m['unit']]})}
    res['models'][m['id']] = rec
    print(m['id'], {k: round(v, 4) for k, v in rec['pooled'].items()}, flush=True)
    del model
    torch.cuda.empty_cache()
# A484 three-level table (student's models; test values come from his own target-test counts)
val = UF.FormalUAVDataset(pilot.SPLIT, pilot.UAV_DIR, 'val', IMAGENET)
names = [s.filename for s in val.samples]
val_loader = torch.utils.data.DataLoader(val, batch_size=8, shuffle=False, num_workers=4)
for s in (17, 42, 123):
    ck = ROOT / f'experiments/uav_A484_formal_fixed400_kY6hnfcR/seed{s}/training/last.pt'
    model = FC.load_dl_sf({'checkpoint': str(ck), 'arch': 'deeplab'}, DEV)
    vr = pilot.evaluate(model, val_loader, names, {n: 0 for n in names}, DEV, 0.0875)
    res['A484'][s] = {'checkpoint_sha256': sha(ck), 'train_in_sample': run(model, a484_rows, 0.0875),
                      'val': {k: vr[k] for k in KEYS}}
    print('A484', s, res['A484'][s]['train_in_sample']['iou@0.5'], res['A484'][s]['val']['iou@0.5'], flush=True)
    del model
    torch.cuda.empty_cache()
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
print('SRC_HELDOUT_DONE', flush=True)
