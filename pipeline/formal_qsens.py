"""Sensitivity of the source-prevalence quantile rule (plan v3: x0.5 and x2 of the source prevalence), computed before
the test from the unlabelled target pool only (484 Moxitaidi UAV training images, labels never read). For the H1
backbones and their sensitivity variants it recomputes each model's pool logit histogram, stores it, and writes the
quantile logits at x0.5, x1 and x2; x1 is checked against the quantile_logit already fixed by formal_pretest.py.
usage: python formal_qsens.py"""
import json
from pathlib import Path

import numpy as np
import torch

import dino_x3 as X
import formal_common as FC
from src.data.e3_training_v1 import E3UnlabeledTargetDataset
from src.models.dinov3_segmentation import build_local_dinov3

DEV = 'cuda:0'
FAMS = {'E2_DL', 'E2_SF', 'DINO_sat', 'DINO_lvd', 'E2_DL_student'}
FACTORS = (0.5, 1.0, 2.0)
models = [m for m in json.loads(Path('formal/models.json').read_text()) if m['family'] in FAMS]
out_dir = Path('formal/pretest_qsens')
out_dir.mkdir(parents=True, exist_ok=True)
pools = {a: E3UnlabeledTargetDataset(FC.PROFILES[a], None, 17) for a in ('deeplab', 'segformer')}
pool_loaders = {a: torch.utils.data.DataLoader(d, batch_size=8, shuffle=False, num_workers=6) for a, d in pools.items()}


def finish(m, ph):
    pre = json.loads((Path('formal/pretest') / f"{m['id']}.json").read_text())
    q = {f: FC.quantile(ph, f * m['source_prior']) for f in FACTORS}
    rec = {'id': m['id'], 'source_prior': m['source_prior'], 'quantile_logit_x0_5': q[0.5], 'quantile_logit_x1': q[1.0],
           'quantile_logit_x2': q[2.0], 'preregistered_quantile_logit': pre['quantile_logit'],
           'x1_minus_preregistered': q[1.0] - pre['quantile_logit']}
    np.save(out_dir / f"{m['id']}.pool_hist.npy", ph)
    (out_dir / f"{m['id']}.json").write_text(json.dumps(rec))
    print(m['id'], 'q x0.5 %.2f x1 %.2f x2 %.2f | prereg %.2f' % (q[0.5], q[1.0], q[2.0], pre['quantile_logit']), flush=True)


for m in [m for m in models if m['arch'] in ('deeplab', 'segformer')]:
    if (out_dir / f"{m['id']}.json").exists():
        continue
    model = FC.load_dl_sf(m, DEV)
    ph = torch.zeros(FC.NB, dtype=torch.int64, device=DEV)
    with torch.no_grad():
        for b in pool_loaders[m['arch']]:
            z = model(b['image'].to(DEV))[:, 0]
            ph += FC.hist_of(z[b['valid'].to(DEV)[:, 0]])
    finish(m, ph.cpu().numpy())
    del model
    torch.cuda.empty_cache()

for variant in ('sat493m', 'lvd1689m'):
    dms = [m for m in models if m['arch'] == 'dino' and m['variant'] == variant and not (out_dir / f"{m['id']}.json").exists()]
    if not dms:
        continue
    enc = build_local_dinov3(X.ROOT / X.CFG['variants'][variant]['snapshot']).to(DEV).eval()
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
        ph = torch.zeros(FC.NB, dtype=torch.int64, device=DEV)
        with torch.no_grad():
            for f, v in zip(pf, pv):
                z = X.logits_of(head, f.float())[0, 0]
                ph += FC.hist_of(z[v])
        finish(m, ph.cpu().numpy())
    del enc, pf
    torch.cuda.empty_cache()
print('QSENS_DONE', flush=True)
