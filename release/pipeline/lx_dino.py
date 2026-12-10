"""Longxi replication: DINOv3 ViT-L/16 (SAT-493M) frozen + 1x1 linear head, exactly the Moxitaidi formal recipe
(dino_formal.py: cached 8-view features, Adam 1e-3, batch 4, 6400 updates, seeds 17/42/123), units A-D of Longxi.
Validation on the 90 Longxi validation tiles only.
usage: python lx_dino.py --outdir lx/dino"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import dino_x3 as X
import lx_common as L
from src.models.dinov3_segmentation import build_local_dinov3
from src.training.segmentation_steps import masked_dice_bce

ap = argparse.ArgumentParser()
ap.add_argument('--outdir', required=True)
args = ap.parse_args()
DEV = X.DEV
VARIANT = 'sat493m'
model = build_local_dinov3(X.ROOT / X.CFG['variants'][VARIANT]['snapshot']).to(DEV).eval()
vrows = L.split_rows('val')
halves = L.val_halves(vrows)
vds = L.LabelledTiles(vrows, raw=True)
vfs, vys, vvs, vh = [], [], [], []
for i, r in enumerate(vrows):
    x, y, v = vds[i]
    vfs.append(X.encode(model, x.unsqueeze(0).to(DEV)))
    vys.append(y.to(DEV).to(torch.uint8)); vvs.append(v.to(DEV)); vh.append(halves[r['filename']])
vdata = (torch.cat(vfs), torch.stack(vys), torch.stack(vvs), torch.tensor(vh, device=DEV))


def encode_rows(rows):
    n = len(rows)
    feats = torch.empty((n * 8, 1024, 32, 32), dtype=torch.float16, device=DEV)
    labels = torch.empty((n * 8, 512, 512), dtype=torch.uint8, device=DEV)
    valids = torch.empty((n * 8, 512, 512), dtype=torch.bool, device=DEV)
    for i, row in enumerate(rows):
        image, label, valid = L.read_tile(row, L.ROOT, 512)
        xs = []
        for k, view in enumerate(X.VIEWS):
            im, la, va = X.apply_geometry(image, label, valid, *view)
            xs.append(torch.from_numpy(im.astype(np.float32) / np.float32(255)))
            labels[i * 8 + k] = torch.from_numpy(la.copy())
            valids[i * 8 + k] = torch.from_numpy(va.copy().astype(bool))
        feats[i * 8:(i + 1) * 8] = X.encode(model, torch.stack(xs).to(DEV)).half()
    return feats, labels, valids


for unit in 'ABCD':
    feats, labels, valids = encode_rows(L.unit_rows(unit))
    prior = L.unit_prior(unit)
    for seed in L.SEEDS_DINO:
        path = Path(args.outdir) / VARIANT / unit / f'seed{seed}.pt'
        if path.exists():
            continue
        torch.manual_seed(seed)
        head = torch.nn.Conv2d(1024, 1, kernel_size=1).to(DEV)
        opt = torch.optim.Adam(head.parameters(), lr=1e-3)
        rng = np.random.default_rng(seed)
        n = feats.shape[0] // 8
        order, pos = rng.permutation(n).tolist(), 0
        for step in range(6400):
            idx = []
            for _ in range(4):
                if pos == n:
                    order, pos = rng.permutation(n).tolist(), 0
                idx.append(order[pos] * 8 + int(rng.integers(0, 8)))
                pos += 1
            idx = torch.tensor(idx, device=DEV)
            loss = masked_dice_bce(X.logits_of(head, feats[idx].float()), labels[idx].unsqueeze(1).float(),
                                   valids[idx].unsqueeze(1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        r = X.evaluate_head(head, *vdata, prior)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'head': head.state_dict(), 'config': {'model': 'dinov3_linear', 'variant': VARIANT, 'unit': unit,
                    'seed': seed, 'lr': 1e-3, 'batch': 4, 'updates': 6400, 'source_prior': prior, 'site': 'Longxi'}}, path)
        path.with_suffix('.val.json').write_text(json.dumps({k: v for k, v in r.items() if k != 'hist_half_label_bin'}))
        print(VARIANT, unit, seed, 'val iou %.3f ap %.3f pred %.4f true %.4f' % (
            r['iou@0.5'], r['ap'], r['pred_pos_frac@0.5'], r['true_pos_frac']), flush=True)
    del feats, labels, valids
    torch.cuda.empty_cache()
print('done', flush=True)
