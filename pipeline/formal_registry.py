"""Builds formal/models.json: every model that enters the one-shot test, with checkpoint SHA-256.
Families: E2_DL (supervisor-trained DeepLab, 10 seeds), E2_DL_student (the student's 12 DeepLab, cross-check),
E2_SF (the student's 12 SegFormer), DINO_sat / DINO_lvd (formal heads), X5_deg3m / X5_deg5m, X5b_blur, X9_<source>, X1_random."""
import glob
import hashlib
import json
import os
from pathlib import Path

import pilot

ROOT = pilot.ROOT
PRIOR = pilot.TRAIN_PREVALENCE


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def manifest_prior(path):
    import csv
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    return sum(int(r['valid_positive_pixels']) for r in rows) / sum(int(r['provisional_valid_pixels']) for r in rows)


models = []


def add(mid, family, unit, seed, arch, path, prior, **kw):
    if os.environ.get('PARTIAL') and not Path(path).exists():
        return  # partial registry while training is still running (pre-test of finished models only)
    models.append({'id': mid, 'family': family, 'unit': unit, 'seed': seed, 'arch': arch, 'checkpoint': str(path),
                   'checkpoint_sha256': sha(path), 'source_prior': prior, **kw})


for u in 'ABCD':
    for s in (17, 42, 123, 1, 2, 3, 4, 5, 6, 7):
        add(f'E2_DL_{u}_s{s}', 'E2_DL', u, s, 'deeplab', Path(f'formal/ckpt/E2_DL/{u}/seed{s}.pt'), PRIOR[u])
for u in 'ABCD':
    tag = 'AN' if u == 'A' else u
    for p in sorted(glob.glob(str(ROOT / f'experiments/uav_{tag}237_deeplab_fixed400_*/seed*/training/last.pt'))):
        s = int(Path(p).parts[-3].replace('seed', ''))
        add(f'E2_DLst_{u}_s{s}', 'E2_DL_student', u, s, 'deeplab', Path(p), PRIOR[u])
add('E2_DLst_A_s42', 'E2_DL_student', 'A', 42, 'deeplab', ROOT / 'experiments/uav_AN237_seed42_400_qZQk3caH/training/last.pt', PRIOR['A'])
for p in sorted(glob.glob(str(ROOT / 'experiments/uav_AN237_segformer_formal200_*/seed*/training/last.pt'))):
    s = int(Path(p).parts[-3].replace('seed', ''))
    add(f'E2_SF_A_s{s}', 'E2_SF', 'A', s, 'segformer', Path(p), PRIOR['A'])
for u in 'BCD':
    for p in sorted(glob.glob(str(ROOT / f'experiments/segformer_BCD_n237_formal200_*/{u}/seed*/training/last.pt'))):
        s = int(Path(p).parts[-3].replace('seed', ''))
        add(f'E2_SF_{u}_s{s}', 'E2_SF', u, s, 'segformer', Path(p), PRIOR[u])
for v, fam in (('sat493m', 'DINO_sat'), ('lvd1689m', 'DINO_lvd')):
    for u in 'ABCD':
        for s in (17, 42, 123):
            add(f'{fam}_{u}_s{s}', fam, u, s, 'dino', Path(f'formal/dino/{v}/{u}/seed{s}.pt'), PRIOR[u], variant=v)
for g in (3, 5):
    for s in (17, 42, 123):
        add(f'X5_C_deg{g}m_s{s}', f'X5_deg{g}m', 'C', s, 'deeplab', Path(f'formal/ckpt/X5/C_deg{g}m/seed{s}.pt'), PRIOR['C'])
for s in (17, 42, 123):
    add(f'X5b_D_blur_s{s}', 'X5b_blur', 'D', s, 'deeplab', Path(f'formal/ckpt/X5b/D_blur/seed{s}.pt'), PRIOR['D'])
    add(f'X1_random_s{s}', 'X1_random', 'A', s, 'deeplab', Path(f'formal/ckpt/X1/random/seed{s}.pt'),
        manifest_prior('manifests/random_train237.csv'))
for src in ('Mengdong', 'Hokkaido', 'Palu', 'Lombok', 'Longxi_SAT', 'Jiuzhai_UAV_0.5m', 'Longxi_UAV'):
    for s in (17, 42, 123):
        add(f'X9_{src}_s{s}', f'X9_{src}', src, s, 'deeplab', Path(f'formal/ckpt/X9/{src}/seed{s}.pt'),
            manifest_prior(f'manifests/{src}.csv'))
ids = [m['id'] for m in models]
assert len(ids) == len(set(ids)), 'duplicate ids'
Path('formal/models.json').write_text(json.dumps(models, indent=1))
print(len(models), 'models;', {f: sum(m['family'] == f for m in models) for f in sorted({m['family'] for m in models})})
