"""Formal DINO heads (X3): frozen DINOv3 ViT-L/16, 1x1 linear head on cached 8-view features, Adam 1e-3, batch 4,
6400 updates, seeds 17/42/123, units A-D; saves each head and its validation metrics. Validation only.
usage: python dino_formal.py --variant sat493m --outdir formal/dino"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import dino_x3 as X
from src.models.dinov3_segmentation import build_local_dinov3
from src.training.segmentation_steps import masked_dice_bce

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True, choices=('lvd1689m', 'sat493m'))
ap.add_argument('--outdir', required=True)
args = ap.parse_args()
DEV = X.DEV
model = build_local_dinov3(X.ROOT / X.CFG['variants'][args.variant]['snapshot']).to(DEV).eval()
val = X.FormalUAVDataset(X.SPLIT, X.UAV_DIR, 'val', 'RGB uint8 / 255')
halves = X.val_halves()
vfs, vys, vvs, vh = [], [], [], []
for i, s in enumerate(val.samples):
    image, label, valid = val[i]
    vfs.append(X.encode(model, image.unsqueeze(0).to(DEV)))
    vys.append(torch.as_tensor(label).reshape(512, 512).to(DEV).to(torch.uint8))
    vvs.append(torch.as_tensor(valid).reshape(512, 512).to(DEV).bool())
    vh.append(halves[s.filename])
vdata = (torch.cat(vfs), torch.stack(vys), torch.stack(vvs), torch.tensor(vh, device=DEV))
for unit in 'ABCD':
    feats, labels, valids = X.encode_unit(model, unit)
    for seed in (17, 42, 123):
        path = Path(args.outdir) / args.variant / unit / f'seed{seed}.pt'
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
        r = X.evaluate_head(head, *vdata, X.TRAIN_PREVALENCE[unit])
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'head': head.state_dict(), 'config': {'model': 'dinov3_linear', 'variant': args.variant, 'unit': unit,
                    'seed': seed, 'lr': 1e-3, 'batch': 4, 'updates': 6400, 'source_prior': X.TRAIN_PREVALENCE[unit]}}, path)
        path.with_suffix('.val.json').write_text(json.dumps(r))
        print(args.variant, unit, seed, 'val iou %.3f ap %.3f pred %.4f' % (r['iou@0.5'], r['ap'], r['pred_pos_frac@0.5']), flush=True)
    del feats, labels, valids
    torch.cuda.empty_cache()
print('done', flush=True)
