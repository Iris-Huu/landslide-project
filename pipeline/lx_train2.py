"""Step-1 validation-only check: train a DeepLab/SegFormer model on a Longxi unit or on a manifest (e.g. all available
off-target tiles) with a chosen number of updates and LR schedule; evaluate on the 90 Longxi validation tiles only
(the test rows are never read). Same recipe as lx_train.py otherwise. No checkpoint unless --save is given.
usage: python lx_train2.py --arch deeplab --unit B --steps 3200 --sched poly --seed 17 --out lx/check/DL_B_3200_s17.json
       python lx_train2.py --arch deeplab --manifest lx/manifests_all/Longxi_D_all.csv --steps 3200 --sched poly ..."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import lx_common as L
import pilot
from lx_train import build
from src.training.segmentation_steps import masked_dice_bce


class ManifestSet(L.TrainSet):
    def __init__(self, rows, seed, preprocessing):
        self.rows, self.seed, self.epoch, self.pre = rows, seed, 1, preprocessing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True, choices=('deeplab', 'segformer'))
    ap.add_argument('--unit', choices=list('ABCD'))
    ap.add_argument('--manifest')
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--sched', choices=('const', 'poly'), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--save')
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit('refusing to overwrite')
    cfg, prof = L.CFG[args.arch], L.PROF[args.arch]
    rows = list(csv.DictReader(open(args.manifest, encoding='utf-8'))) if args.manifest else L.unit_rows(args.unit)
    prior = sum(int(r['valid_positive_pixels']) for r in rows) / sum(int(r['provisional_valid_pixels']) for r in rows)
    device = 'cuda:0'
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    train = ManifestSet(rows, args.seed, prof['preprocessing'])
    vrows = L.split_rows('val')
    val_loader = torch.utils.data.DataLoader(L.LabelledTiles(vrows), batch_size=8, shuffle=False, num_workers=4)
    names, halves = [r['filename'] for r in vrows], L.val_halves(vrows)
    model = build(args.arch).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    base_lr = cfg['learning_rate']
    rec = {'arch': args.arch, 'unit': args.unit, 'manifest': args.manifest, 'n_tiles': len(rows), 'steps': args.steps,
           'sched': args.sched, 'seed': args.seed, 'source_prior': prior,
           'evaluation': '90 Longxi validation tiles; test never opened', 'loss_every_200': []}
    rng = np.random.default_rng(args.seed)
    step, epoch, started, running = 0, 1, time.time(), []
    while step < args.steps:
        train.set_epoch(epoch)
        order = rng.permutation(len(train))
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train, order.tolist()), batch_size=8, shuffle=False,
                                             num_workers=6, drop_last=True)
        for image, label, valid in loader:
            if args.sched == 'poly':
                for g in opt.param_groups:
                    g['lr'] = base_lr * (1 - step / args.steps) ** 0.9
            image = image.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            label, valid = label.to(device, non_blocking=True), valid.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = masked_dice_bce(model(image), label, valid, cfg['bce_weight'], cfg['dice_weight'], cfg['dice_smooth'])
            loss.backward()
            opt.step()
            running.append(float(loss.detach()))
            step += 1
            if step % 200 == 0:
                rec['loss_every_200'].append([step, float(np.mean(running))]); running = []
            if step >= args.steps:
                break
        epoch += 1
    rec['minutes'] = round((time.time() - started) / 60, 2)
    r = pilot.evaluate(model, val_loader, names, halves, device, prior)
    rec['val'] = {k: v for k, v in r.items() if k != 'hist_half_label_bin'}
    rec['val']['pred_over_true'] = r['pred_pos_frac@0.5'] / r['true_pos_frac']
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save({'model': model.state_dict()}, args.save)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(out.name, 'val iou %.3f ap %.3f pred/true %.2f (%.1f min)' % (r['iou@0.5'], r['ap'], rec['val']['pred_over_true'],
                                                                      rec['minutes']), flush=True)


if __name__ == '__main__':
    main()
