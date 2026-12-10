"""Longxi replication, pre-test computations (validation tiles and the unlabelled pool only; no test tile is opened).
Per model (as formal_pretest.py / formal_qsens.py at Moxitaidi): validation metrics, the validation-chosen threshold
(0.005 grid, pooled tile-level IoU), the source-prevalence quantile logit on the pool at x0.5 / x1 / x2, the SCALAR
Logit-Otsu (LOC) threshold on the pool, and the pool predicted-positive fraction at logit 0 (label-free alarm).
usage: python lx_pretest.py"""
import json
from pathlib import Path

import numpy as np
import torch

import dino_x3 as X
import formal_common as FC
import lx_common as L
import pilot
from src.models.dinov3_segmentation import build_local_dinov3

DEV = 'cuda:0'
models = json.loads(Path('lx/models.json').read_text())
out_dir = Path('lx/pretest'); out_dir.mkdir(parents=True, exist_ok=True)
vrows = L.split_rows('val')
names, halves = [r['filename'] for r in vrows], L.val_halves(vrows)
val_loader = torch.utils.data.DataLoader(L.LabelledTiles(vrows), batch_size=8, shuffle=False, num_workers=4)
pool_loader = torch.utils.data.DataLoader(L.PoolTiles(), batch_size=8, shuffle=False, num_workers=6)
KEEP = ('iou@0.5', 'precision@0.5', 'recall@0.5', 'pred_pos_frac@0.5', 'true_pos_frac', 'ap', 'oracle_iou',
        'oracle_threshold', 'cv_iou', 'prior_iou', 'hist_half_label_bin')


def finish(m, valr, ph):
    t_val, val_iou_at_t = FC.val_threshold(valr['hist_half_label_bin'])
    prior = m['source_prior']
    rec = {'id': m['id'], 'val': {k: valr[k] for k in KEEP}, 'val_threshold': t_val, 'val_iou_at_val_threshold': val_iou_at_t,
           'quantile_logit': FC.quantile(ph, prior), 'quantile_logit_x0_5': FC.quantile(ph, 0.5 * prior),
           'quantile_logit_x2': FC.quantile(ph, 2.0 * prior), 'loc_logit': FC.otsu_scalar(ph),
           'pool_pred_pos_at_0': float(np.asarray(ph)[FC.EDGES_LEFT >= 0].sum() / np.asarray(ph).sum())}
    np.save(out_dir / f"{m['id']}.pool_hist.npy", ph)
    (out_dir / f"{m['id']}.json").write_text(json.dumps(rec))
    print(m['id'], 'val iou %.3f ap %.3f t_val %.3f q %.2f loc %.2f pool_pp %.4f prior %.4f' % (
        valr['iou@0.5'], valr['ap'], t_val, rec['quantile_logit'], rec['loc_logit'], rec['pool_pred_pos_at_0'], prior), flush=True)


for m in [m for m in models if m['arch'] in ('deeplab', 'segformer')]:
    if (out_dir / f"{m['id']}.json").exists():
        continue
    if L.sha(m['checkpoint']) != m['checkpoint_sha256']:
        raise SystemExit('checkpoint changed: ' + m['id'])
    model = FC.load_dl_sf(m, DEV)
    valr = pilot.evaluate(model, val_loader, names, halves, DEV, m['source_prior'])
    model.eval()
    ph = torch.zeros(FC.NB, dtype=torch.int64, device=DEV)
    with torch.no_grad():
        for b in pool_loader:
            z = model(b['image'].to(DEV))[:, 0]
            ph += FC.hist_of(z[b['valid'].to(DEV)[:, 0]])
    finish(m, valr, ph.cpu().numpy())
    del model
    torch.cuda.empty_cache()

dms = [m for m in models if m['arch'] == 'dino' and not (out_dir / f"{m['id']}.json").exists()]
if dms:
    enc = build_local_dinov3(X.ROOT / X.CFG['variants']['sat493m']['snapshot']).to(DEV).eval()
    vds = L.LabelledTiles(vrows, raw=True)
    vfs, vys, vvs, vh = [], [], [], []
    for i, r in enumerate(vrows):
        x, y, v = vds[i]
        vfs.append(X.encode(enc, x.unsqueeze(0).to(DEV)))
        vys.append(y.to(DEV).to(torch.uint8)); vvs.append(v.to(DEV)); vh.append(halves[r['filename']])
    vdata = (torch.cat(vfs), torch.stack(vys), torch.stack(vvs), torch.tensor(vh, device=DEV))
    pds = L.PoolTiles(raw=True)
    pf, pv = [], []
    for i in range(len(pds)):
        b = pds[i]
        pf.append(X.encode(enc, b['image'].unsqueeze(0).to(DEV)).half())
        pv.append(b['valid'][0].to(DEV))
    for m in dms:
        if L.sha(m['checkpoint']) != m['checkpoint_sha256']:
            raise SystemExit('checkpoint changed: ' + m['id'])
        head = torch.nn.Conv2d(1024, 1, kernel_size=1).to(DEV)
        head.load_state_dict(torch.load(m['checkpoint'], map_location='cpu', weights_only=False)['head'])
        valr = X.evaluate_head(head, *vdata, m['source_prior'])
        ph = torch.zeros(FC.NB, dtype=torch.int64, device=DEV)
        with torch.no_grad():
            for f, v in zip(pf, pv):
                ph += FC.hist_of(X.logits_of(head, f.float())[0, 0][v])
        finish(m, valr, ph.cpu().numpy())
    del enc, pf
    torch.cuda.empty_cache()
print('LX_PRETEST_DONE', flush=True)
