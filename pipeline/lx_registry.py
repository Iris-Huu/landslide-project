"""Longxi replication: lx/models.json, every model that enters the one-shot Longxi test, with checkpoint SHA-256.
Family names follow the Moxitaidi statistics (E2_DL = DeepLab, E2_SF = SegFormer, DINO_sat = DINOv3 SAT linear head)."""
import json
from pathlib import Path

import lx_common as L

models = []


def add(mid, family, unit, seed, arch, path, **kw):
    models.append({'id': mid, 'family': family, 'unit': unit, 'seed': seed, 'arch': arch, 'checkpoint': str(path),
                   'checkpoint_sha256': L.sha(path), 'source_prior': L.unit_prior(unit), **kw})


for tag, fam, arch in (('DL', 'E2_DL', 'deeplab'), ('SF', 'E2_SF', 'segformer')):
    for u in 'ABCD':
        for s in L.SEEDS_FT:
            add(f'LX_{tag}_{u}_s{s}', fam, u, s, arch, Path(f'lx/ckpt/{tag}/{u}/seed{s}.pt'))
for u in 'ABCD':
    for s in L.SEEDS_DINO:
        add(f'LX_DINO_sat_{u}_s{s}', 'DINO_sat', u, s, 'dino', Path(f'lx/dino/sat493m/{u}/seed{s}.pt'), variant='sat493m')
ids = [m['id'] for m in models]
assert len(ids) == len(set(ids)) == 92
Path('lx/models.json').write_text(json.dumps(models, indent=1))
print(len(models), 'models')
