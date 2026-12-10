"""Step 2 addendum preregistration (Longxi): few-label fine-tuning versus threshold-only. Writes lx/ft/jobs.json and
lx/FT_PREREG.json (frozen) or, with --draft, lx/FT_PREREG_DRAFT.json (for the validation dry run of ft_run.py).
The Longxi test band was opened once (12:28 UTC) for the main preregistration; this addendum is its second use and is
reported as a preregistered secondary analysis.
usage: python ft_prereg.py --draft   |   python ft_prereg.py"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import lx_common as L
from formal_stats import load

ap = argparse.ArgumentParser()
ap.add_argument('--draft', action='store_true')
args = ap.parse_args()
for p in ('lx/FT_PREREG.json', 'lx/ft/runs', 'lx/ft/opened', 'lx/ft/hist'):
    if Path(p).exists():
        raise SystemExit(f'{p} exists: the addendum is frozen or has run; refusing')
main = json.loads(Path('lx/PREREGISTRATION.json').read_text())
# the stored histograms must be the ones of the main preregistration / the completed test run
tlog = json.loads(Path('lx/test/ACCESS_LOG.json').read_text())
for m in main['models']:
    pv = f"lx/valdry/hist/{m['id']}__orig.npz"
    assert main['dependency_sha256'][pv] == L.sha(pv), pv
    assert tlog['hist_sha256'][m['id']] == L.sha(f"lx/test/hist/{m['id']}__orig.npz"), m['id']
ids0 = main['models'][0]['id']
vids, vh = load('lx/valdry', ids0, 'orig')
vcols = np.unique(vids[:, 2])
vpos = np.stack([vh[vids[:, 2] == c].sum(0) for c in vcols])[:, 1].sum(1) > 0
# the label-budget draws of the main preregistration (lx_stats.py): same generator, same order, same redraw rule
rng = np.random.default_rng(20261207)
subsets = {}
for k in (1, 2, 4, 8):
    subsets[k] = []
    while len(subsets[k]) < 500:
        sel = rng.choice(len(vcols), size=k, replace=False)
        if vpos[sel].any():
            subsets[k].append(sel)
draws = {}
for k in (1, 4):
    for d in range(3):
        draws[f'k{k}d{d}'] = {'k': k, 'sel': [int(x) for x in subsets[k][d]], 'cols': [int(vcols[i]) for i in subsets[k][d]]}
draws['k16'] = {'k': len(vcols), 'sel': list(range(len(vcols))), 'cols': [int(c) for c in vcols]}
dups = {k: len({tuple(sorted(draws[f'k{k}d{d}']['cols'])) for d in range(3)}) < 3 for k in (1, 4)}
SEEDS = (17, 42, 123, 1, 2)
CELLS = (('E2_DL', 'DL', 'deeplab', 'B'), ('E2_DL', 'DL', 'deeplab', 'C'), ('E2_DL', 'DL', 'deeplab', 'D'),
         ('E2_SF', 'SF', 'segformer', 'B'), ('E2_SF', 'SF', 'segformer', 'D'))
expected = {(f, u) for f, us in main['collapsed_cells'].items() for u in us}
assert {(f, u) for f, _, _, u in CELLS} == expected, 'cells must be the validation-selected collapsed cells'
models = {m['id']: m for m in main['models']}
jobs, base = {}, {}
for fam, tag, arch, u in CELLS:
    for s in SEEDS:
        mid = f'LX_{tag}_{u}_s{s}'
        base[mid] = {k: models[mid][k] for k in ('id', 'family', 'unit', 'seed', 'arch', 'checkpoint', 'checkpoint_sha256',
                                                 'source_prior', 'val_threshold')}
        for dn, d in draws.items():
            jobs[f'ft_{tag}_{u}_s{s}_{dn}'] = {'kind': 'ft', 'arch': arch, 'family': fam, 'unit': u, 'seed': s, 'draw': dn,
                                               'k': d['k'], 'cols': d['cols'], 'base': mid, 'updates': 100}
for tag, arch in (('DL', 'deeplab'), ('SF', 'segformer')):
    for s in SEEDS:
        for dn, d in draws.items():
            jobs[f'scratch_{tag}_s{s}_{dn}'] = {'kind': 'scratch', 'arch': arch, 'seed': s, 'draw': dn, 'k': d['k'],
                                                'cols': d['cols'], 'updates': int(L.CFG[arch]['max_updates'])}
Path('lx/ft').mkdir(parents=True, exist_ok=True)
jpath = Path('lx/ft/jobs.json')
if jpath.exists() and json.loads(jpath.read_text()) != jobs:
    raise SystemExit('lx/ft/jobs.json differs from this construction')
jpath.write_text(json.dumps(jobs, indent=1))
rules = {
    'question': 'With the same k labelled target blocks, does fine-tuning the off-target model recover more of the gap to '
                'A than only re-choosing its threshold on those blocks; and does the off-target initialisation help '
                'compared with training only on the k blocks?',
    'cells_seeds_draws': 'Longxi collapsed cells DeepLab B/C/D and SegFormer B/D (the validation-selected collapsed_cells '
                         'of the main preregistration); base seeds 17, 42, 123, 1, 2; draws = the first 3 label-budget '
                         'draws for k = 1 and k = 4 of the main preregistration (merged validation block columns, same '
                         'generator) and all 16 blocks. Duplicate draws (same columns): ' + json.dumps(dups) + '.',
    'recipe': 'ft: from the off-target checkpoint, 100 updates; scratch: ImageNet encoder, DeepLab 400 / SegFormer 200 '
              'updates; both Adam 1e-4, batch 8, flips / quarter turns, BCE + Dice on valid pixels inside the drawn '
              'blocks (TF32 on for training); BatchNorm in train mode (its statistics adapt to the target blocks, stated '
              'in the text). A job whose loss becomes non-finite stops, is recorded as diverged and never opens the test.',
    'thresholds': 'primary 0.5; secondary: chosen on the drawn blocks exactly as the threshold-only baseline (fused '
                  'validation mosaic of the drawn columns, 0.005 probability grid on the logit bins, pooled IoU, first '
                  'maximum). Threshold-only baseline: the base model with the threshold chosen on the same blocks from '
                  'the stored validation histograms. Evaluation in the numerical setting of lx_eval.py (TF32 off).',
    'comparisons': '(1) primary: ft at 0.5 vs threshold-only, paired by cell, seed and draw; (2) ft at the k-block '
                   'threshold vs threshold-only; (3) ft at 0.5 vs scratch at 0.5 (same arch, seed, draw). Per cell and k '
                   '(k = 1 and 4 pooled over draws: 15 planned pairs; k = 16: 5). Decision: better if the median paired '
                   'IoU difference > 0 and >= 80 % of the PLANNED pairs are positive (missing or diverged jobs count as '
                   'not positive); worse if median < 0 and >= 80 % of planned pairs negative; otherwise no clear '
                   'difference. Gap closed = (IoU_method(u) - IoU_0.5(u)) / (IoU_0.5(A) - IoU_0.5(u)) with the cell means '
                   'over the 5 base seeds in the denominator; A = the main-preregistration A models at 0.5.',
    'reading': 'If ft at 0.5 is better than threshold-only at both k = 4 and k = 16 in at least 4 of 5 cells: the labelled '
               'blocks should be used for fine-tuning; threshold-only is the fallback for k = 1. If scratch is not worse '
               'than ft: with a few target blocks the off-target archive adds little. If ft is worse than threshold-only: '
               'few-label fine-tuning of collapsed models is unstable. All outcomes are reported.',
    'test_access': 'Second use of the Longxi test band; every job opens it at most once (atomic marker written before '
                   'the first test tile is read; a job with a marker never runs again; markers without a result are '
                   'reported).'}
scripts = ['ft_run.py', 'ft_prereg.py', 'ft_stats.py', 'ft_queue.sh', 'lx_common.py', 'lx_train.py', 'formal_common.py',
           'formal_test_eval.py', 'formal_stats.py', 'pilot.py', 'dino_x3.py']
deps = ['lx/PREREGISTRATION.json', 'lx/split.csv', 'lx/ft/jobs.json', 'lx/test/ACCESS_LOG.json'] + [f'lx/units/{u}.csv' for u in 'ABCD']
deps += sorted(str(p) for p in Path('lx/valdry/hist').glob('*__orig.npz'))
deps += sorted(str(p) for p in Path('lx/test/hist').glob('*__orig.npz'))
deps += sorted(str(p) for p in (L.ROOT / 'src').rglob('*.py'))
deps += sorted(str(p) for p in (L.ROOT / 'configs/protocols/current').glob('*.json'))
pre = {'site': 'Longxi', 'addendum': 'few-label fine-tuning', 'status': 'draft' if args.draft else 'frozen',
       'frozen_utc': datetime.now(timezone.utc).isoformat(), 'main_prereg_sha256': L.sha('lx/PREREGISTRATION.json'),
       'draws': draws, 'duplicate_draws': dups, 'n_jobs': len(jobs), 'base_models': list(base.values()), 'rules': rules,
       'script_sha256': {s: L.sha(s) for s in scripts}, 'dependency_sha256': {d: L.sha(d) for d in deps}}
if not args.draft:
    dry = Path('lx/ft/dry/runs')
    if not dry.exists() or len(list(dry.glob('*.json'))) < 3:
        raise SystemExit('run the validation dry run first')
    rename = {'test_iou@0.5': 'val_band_iou@0.5', 'test_iou@k_threshold': 'val_band_iou@k_threshold'}
    pre['dry_run_note'] = ('validation-band dry run (ft_run.py --dry-run, draft addendum); the drawn blocks lie inside the '
                           'evaluated band, so these IoU values only check the pipeline; the test band was not read')
    pre['dry_run_results'] = {p.stem: {rename.get(k, k): v for k, v in json.loads(p.read_text()).items()
                                       if k in ('test_iou@0.5', 'test_iou@k_threshold', 'minutes', 'diverged', 'n_train_tiles',
                                                'split')}
                              for p in dry.glob('*.json')}
out = Path('lx/FT_PREREG_DRAFT.json' if args.draft else 'lx/FT_PREREG.json')
out.write_text(json.dumps(pre, indent=1))
print(out, L.sha(out), len(jobs), 'jobs', 'duplicates', dups, {k: v['cols'] for k, v in draws.items()})
