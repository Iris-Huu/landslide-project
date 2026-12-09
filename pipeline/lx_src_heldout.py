"""Step-1 validation-only check: predicted-positive fraction of every Longxi DeepLab / SegFormer model on held-out tiles
of its OWN sources (never the Longxi validation or test rows).
A: the 247 pool tiles not in A (Longxi UAV training region); B: 247 eligible Longxi SAT tiles not in B (uav_row <= 79,
seed 17); C, D: up to 60 positive tiles per source outside the unit (seed 17), as src_heldout.py at Moxitaidi.
Writes lx/src_heldout.json."""
import csv
import json
import random
from pathlib import Path

import torch

import formal_common as FC
import lx_common as L
import pilot

DEV = 'cuda:0'
ROOT = L.ROOT
split = {r['filename']: r for r in L.rows_of(L.SPLIT)}
units = {u: L.unit_rows(u) for u in 'ABCD'}
used = {u: {(r['source'], r['filename']) for r in units[u]} for u in 'ABCD'}
audit = [r for r in csv.DictReader(open(ROOT / 'data/interim/audits/e2_cd_candidate_audit_v1/per_image.csv', encoding='utf-8-sig'))
         if r['status'] == 'ok' and float(r['valid_positive_fraction']) > 0]
inv = {s: [r for r in csv.DictReader(open(f'lx/inventory_{s}.csv', encoding='utf-8')) if r['status'] == 'ok']
       for s in ('Moxitaidi_UAV_0.6m', 'Moxitaidi_SAT', 'longxi_sat')}


def as_row(r, source):
    return {'source': source, 'filename': r['filename'], 'img_path': r['img_path'], 'mask_path': r['mask_path'],
            'img_sha256': r['img_sha256'], 'mask_sha256': r['mask_sha256']}


held = {}
pool = {r['filename'] for r in L.rows_of(L.POOL)}
held['A'] = [as_row(split[f], 'Longxi_UAV') for f in sorted(pool) if ('Longxi_UAV', f) not in used['A']]
sat_ok = sorted([r for r in inv['longxi_sat'] if float(r['uav_row']) <= 79.0 and ('Longxi_SAT', r['filename']) not in used['B']],
                key=lambda r: r['filename'])
held['B'] = [as_row(r, 'Longxi_SAT') for r in random.Random(17).sample(sat_ok, 247)]
per_source = {}
for u in 'CD':
    rows = []
    for s in sorted({r['source'] for r in units[u]}):
        src_rows = inv[s] if s in inv else [r for r in audit if r['source'] == s]
        cand = sorted([r for r in src_rows if (s, r['filename']) not in used[u] and int(r['valid_positive_pixels']) > 0],
                      key=lambda r: r['filename'])
        pick = [as_row(r, s) for r in random.Random(17).sample(cand, min(60, len(cand)))]
        per_source[s] = pick
        rows += pick
    held[u] = rows


class Rows(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image, label, valid = L.read_tile(self.rows[i], ROOT, 512)
        from src.data.preprocessing import IMAGENET, preprocess_rgb_uint8
        x = preprocess_rgb_uint8(image.copy(), IMAGENET)
        return torch.from_numpy(x.copy()), torch.from_numpy(label.copy()), torch.from_numpy(valid.copy().astype(bool))


def run(model, rows, prior):
    names = [str(i) for i in range(len(rows))]
    loader = torch.utils.data.DataLoader(Rows(rows), batch_size=8, shuffle=False, num_workers=4)
    r = pilot.evaluate(model, loader, names, {n: 0 for n in names}, DEV, prior)
    return {k: r[k] for k in ('iou@0.5', 'ap', 'pred_pos_frac@0.5', 'true_pos_frac')}


models = json.loads(Path('lx/models.json').read_text())
res = {'rules_sha256': L.sha('step1_rules.md'), 'n_tiles': {u: len(v) for u, v in held.items()},
       'n_per_source': {s: len(v) for s, v in per_source.items()}, 'models': {}}
print(res['n_tiles'], res['n_per_source'], flush=True)
for m in [m for m in models if m['arch'] in ('deeplab', 'segformer')]:
    model = FC.load_dl_sf(m, DEV)
    rec = {'family': m['family'], 'unit': m['unit'], 'seed': m['seed'], 'pooled': run(model, held[m['unit']], m['source_prior'])}
    if m['unit'] in 'CD':
        rec['per_source'] = {s: run(model, per_source[s], m['source_prior'])
                             for s in sorted({r['source'] for r in units[m['unit']]})}
    res['models'][m['id']] = rec
    p = rec['pooled']
    print(m['id'], 'held-out pred %.4f true %.4f' % (p['pred_pos_frac@0.5'], p['true_pos_frac']), flush=True)
    del model
    torch.cuda.empty_cache()
Path('lx/src_heldout.json').write_text(json.dumps(res, indent=1))
print('SRC_HELDOUT_DONE', flush=True)
