"""Pre-test computations for every model in formal/models.json, using only the 71 validation tiles and the unlabelled
target pool (484 Moxitaidi UAV training images, labels never read); no test tile is opened.
Per model: validation metrics (0.5 and the validation-chosen threshold), pool-based source-prevalence quantile and
SCALAR-exact Logit-Otsu thresholds, and for E2 DeepLab/SegFormer the AdaBN BatchNorm buffers (+ their validation metrics).
usage: python formal_pretest.py [--families E2_DL,E2_SF,...]"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import pilot
import dino_x3 as X
import formal_common as FC
import src.data.uav_formal_v1 as UF
from src.data.e3_training_v1 import E3UnlabeledTargetDataset
from src.data.preprocessing import IMAGENET
from src.models.dinov3_segmentation import build_local_dinov3

ap = argparse.ArgumentParser()
ap.add_argument('--families', default='')
args = ap.parse_args()
DEV = 'cuda:0'
models = json.loads(Path('formal/models.json').read_text())
if args.families:
    keep = set(args.families.split(','))
    models = [m for m in models if m['family'] in keep]
out_dir = Path('formal/pretest'); out_dir.mkdir(parents=True, exist_ok=True)
val = UF.FormalUAVDataset(pilot.SPLIT, pilot.UAV_DIR, 'val', IMAGENET)
names = [s.filename for s in val.samples]
halves = pilot.val_halves()
val_loader = torch.utils.data.DataLoader(val, batch_size=8, shuffle=False, num_workers=4)
pools = {a: E3UnlabeledTargetDataset(FC.PROFILES[a], None, 17) for a in ('deeplab', 'segformer')}
pool_loaders = {a: torch.utils.data.DataLoader(d, batch_size=8, shuffle=False, num_workers=6) for a, d in pools.items()}


def keep_metrics(r):
    return {k: r[k] for k in ('iou@0.5', 'precision@0.5', 'recall@0.5', 'pred_pos_frac@0.5', 'true_pos_frac', 'ap',
                              'oracle_iou', 'oracle_threshold', 'cv_iou', 'prior_iou', 'hist_half_label_bin')}


def finish(m, valr, pool_hist, extra=None):
    t_val, val_iou_at_t = FC.val_threshold(valr['hist_half_label_bin'])
    rec = {'id': m['id'], 'val': keep_metrics(valr), 'val_threshold': t_val, 'val_iou_at_val_threshold': val_iou_at_t,
           'quantile_logit': FC.quantile(pool_hist, m['source_prior']), 'loc_logit': FC.otsu_scalar(pool_hist),
           'pool_pred_pos_at_0': float(np.asarray(pool_hist)[FC.EDGES_LEFT >= 0].sum() / np.asarray(pool_hist).sum())}
    if extra:
        rec.update(extra)
    (out_dir / f"{m['id']}.json").write_text(json.dumps(rec))
    print(m['id'], 'val iou %.3f ap %.3f t_val %.3f q %.2f loc %.2f' % (
        valr['iou@0.5'], valr['ap'], t_val, rec['quantile_logit'], rec['loc_logit']), flush=True)


# DeepLab / SegFormer
for m in [m for m in models if m['arch'] in ('deeplab', 'segformer')]:
    if (out_dir / f"{m['id']}.json").exists():
        continue
    model = FC.load_dl_sf(m, DEV)
    valr = pilot.evaluate(model, val_loader, names, halves, DEV, m['source_prior'])
    model.eval()
    ph = torch.zeros(FC.NB, dtype=torch.int64, device=DEV)
    with torch.no_grad():
        for b in pool_loaders[m['arch']]:
            z = model(b['image'].to(DEV))[:, 0]
            ph += FC.hist_of(z[b['valid'].to(DEV)[:, 0]])
    extra = None
    if m['family'] in ('E2_DL', 'E2_SF'):
        buffers = FC.adabn_(model, pool_loaders[m['arch']], DEV)
        path = out_dir / f"{m['id']}.adabn.pt"
        torch.save(buffers, path)
        adar = pilot.evaluate(model, val_loader, names, halves, DEV, m['source_prior'])
        extra = {'adabn_buffers': str(path), 'adabn_val': keep_metrics(adar)}
    finish(m, valr, ph.cpu().numpy(), extra)
    del model
    torch.cuda.empty_cache()

# DINO (frozen encoder + saved heads)
for variant in ('sat493m', 'lvd1689m'):
    dms = [m for m in models if m['arch'] == 'dino' and m['variant'] == variant and not (out_dir / f"{m['id']}.json").exists()]
    if not dms:
        continue
    enc = build_local_dinov3(X.ROOT / X.CFG['variants'][variant]['snapshot']).to(DEV).eval()
    v2 = UF.FormalUAVDataset(pilot.SPLIT, pilot.UAV_DIR, 'val', 'RGB uint8 / 255')
    vfs, vys, vvs, vh = [], [], [], []
    for i, s in enumerate(v2.samples):
        image, label, valid = v2[i]
        vfs.append(X.encode(enc, image.unsqueeze(0).to(DEV)))
        vys.append(torch.as_tensor(label).reshape(512, 512).to(DEV).to(torch.uint8))
        vvs.append(torch.as_tensor(valid).reshape(512, 512).to(DEV).bool())
        vh.append(halves[s.filename])
    vdata = (torch.cat(vfs), torch.stack(vys), torch.stack(vvs), torch.tensor(vh, device=DEV))
    pool = pools['deeplab']
    pf, pv = [], []
    for i in range(len(pool)):
        rgb, valid = pool.read_raw(i)
        x = torch.from_numpy(rgb.astype(np.float32) / np.float32(255)).unsqueeze(0).to(DEV)
        pf.append(X.encode(enc, x).half())
        pv.append(torch.from_numpy(np.asarray(valid, dtype=bool)).to(DEV))
    for m in dms:
        ck = torch.load(m['checkpoint'], map_location='cpu', weights_only=False)
        head = torch.nn.Conv2d(1024, 1, kernel_size=1).to(DEV)
        head.load_state_dict(ck['head'])
        valr = X.evaluate_head(head, *vdata, m['source_prior'])
        ph = torch.zeros(FC.NB, dtype=torch.int64, device=DEV)
        with torch.no_grad():
            for f, v in zip(pf, pv):
                z = X.logits_of(head, f.float())[0, 0]
                ph += FC.hist_of(z[v])
        finish(m, valr, ph.cpu().numpy())
    del enc, pf
    torch.cuda.empty_cache()
print('PRETEST_DONE', flush=True)
