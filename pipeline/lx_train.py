"""Longxi replication: train one DeepLabV3+/ResNet-50 (400 updates) or SegFormer MiT-B2 (200 updates) model on a Longxi
N237 unit with the student's frozen settings (ImageNet encoder, batch 8, Adam 1e-4, BCE + Dice, flips / quarter turns,
last checkpoint); evaluate on the 90 Longxi validation tiles only (the test rows are never opened).
usage: python lx_train.py --arch deeplab --unit A --seed 17 --out lx/runs/DL_A_s17.json --save lx/ckpt/DL/A/seed17.pt"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lx_common as L
import pilot
from src.models.deeplabv3plus import build_deeplabv3plus
from src.models.segformer import build_segformer
from src.training.segmentation_steps import masked_dice_bce


def build(arch):
    prof = L.PROF[arch]
    if arch == 'deeplab':
        return build_deeplabv3plus('resnet50', L.ROOT / prof['weights']['path'])[0]
    return build_segformer('mit_b2', L.ROOT / prof['weights']['path'], pretrained_required=True,
                           expected_sha256=prof['weights']['sha256'])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', required=True, choices=('deeplab', 'segformer'))
    ap.add_argument('--unit', required=True, choices=list('ABCD'))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--save', required=True)
    args = ap.parse_args()
    out, save = Path(args.out), Path(args.save)
    if out.exists() or save.exists():
        raise SystemExit('refusing to overwrite')
    cfg, prof = L.CFG[args.arch], L.PROF[args.arch]
    steps = int(cfg['max_updates'])
    device = 'cuda:0'
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    train = L.TrainSet(args.unit, args.seed, prof['preprocessing'])
    prior = L.unit_prior(args.unit)
    vrows = L.split_rows('val')
    val_loader = torch.utils.data.DataLoader(L.LabelledTiles(vrows), batch_size=8, shuffle=False, num_workers=4)
    names, halves = [r['filename'] for r in vrows], L.val_halves(vrows)
    model = build(args.arch).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    rec = {'arch': args.arch, 'unit': args.unit, 'seed': args.seed, 'steps': steps, 'batch': 8, 'lr': cfg['learning_rate'],
           'source_prior': prior, 'augmentation': cfg['augmentation'], 'preprocessing': prof['preprocessing'],
           'evaluation': '90 Longxi validation tiles; test never opened', 'loss_every_50': []}
    rng = np.random.default_rng(args.seed)
    step, epoch, started, running = 0, 1, time.time(), []
    while step < steps:
        train.set_epoch(epoch)
        order = rng.permutation(len(train))
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train, order.tolist()), batch_size=8, shuffle=False,
                                             num_workers=6, drop_last=True)
        for image, label, valid in loader:
            image = image.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            label, valid = label.to(device, non_blocking=True), valid.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = masked_dice_bce(model(image), label, valid, cfg['bce_weight'], cfg['dice_weight'], cfg['dice_smooth'])
            loss.backward()
            opt.step()
            running.append(float(loss.detach()))
            step += 1
            if step % 50 == 0:
                rec['loss_every_50'].append([step, float(np.mean(running))]); running = []
            if step >= steps:
                break
        epoch += 1
    rec['minutes'] = round((time.time() - started) / 60, 2)
    r = pilot.evaluate(model, val_loader, names, halves, device, prior)
    rec['val'] = {k: v for k, v in r.items() if k != 'hist_half_label_bin'}
    save.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'config': {'model': args.arch, 'unit': args.unit, 'seed': args.seed,
                'steps': steps, 'source_prior': prior, 'trainer': Path(sys.argv[0]).name}}, save)
    rec['checkpoint'] = str(save)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(args.arch, args.unit, args.seed, 'val iou %.3f ap %.3f pred %.4f true %.4f' % (
        r['iou@0.5'], r['ap'], r['pred_pos_frac@0.5'], r['true_pos_frac']), flush=True)


if __name__ == '__main__':
    main()
