"""Step 2b addendum preregistration (Longxi): the target-site model A fine-tuned on the same k labelled validation
blocks with the same recipe as the step-2 off-target models, as their fair reference. Writes lx/fta/jobs.json and
lx/FTA_PREREG.json (frozen) or, with --draft, lx/FTA_PREREG_DRAFT.json (for the validation dry run of fta_run.py).
This is the third use of the Longxi test band (main preregistration 12:28 UTC; step-2 addendum 15:31 UTC).
usage: python fta_prereg.py --draft   |   python fta_prereg.py"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import lx_common as L

ap = argparse.ArgumentParser()
ap.add_argument('--draft', action='store_true')
args = ap.parse_args()
for p in ('lx/FTA_PREREG.json', 'lx/fta/runs', 'lx/fta/opened', 'lx/fta/hist'):
    if Path(p).exists():
        raise SystemExit(f'{p} exists: the addendum is frozen or has run; refusing')
ft = json.loads(Path('lx/FT_PREREG.json').read_text())
assert ft['status'] == 'frozen', 'step-2 addendum must be frozen'
ftst = json.loads(Path('lx/ft/FT_STATS.json').read_text())
assert not ftst['missing_jobs'] and not ftst['diverged_jobs'] and not ftst['opened_without_result'], 'step 2 incomplete'
main = json.loads(Path('lx/PREREGISTRATION.json').read_text())
models = {m['id']: m for m in main['models']}
ftjobs = json.loads(Path('lx/ft/jobs.json').read_text())
SEEDS = (17, 42, 123, 1, 2)
draws = ft['draws']  # the step-2 draws, unchanged
jobs, base = {}, {}
for tag, arch, fam in (('DL', 'deeplab', 'E2_DL'), ('SF', 'segformer', 'E2_SF')):
    for s in SEEDS:
        mid = f'LX_{tag}_A_s{s}'
        base[mid] = {k: models[mid][k] for k in ('id', 'family', 'unit', 'seed', 'arch', 'checkpoint', 'checkpoint_sha256',
                                                 'source_prior', 'val_threshold')}
        assert L.sha(base[mid]['checkpoint']) == base[mid]['checkpoint_sha256'], mid
        for dn, d in draws.items():
            ref = ftjobs[f'ft_{tag}_B_s{s}_{dn}']  # same recipe, seed, columns as the step-2 off-target job
            jobs[f'ftA_{tag}_s{s}_{dn}'] = {'kind': 'ft', 'arch': arch, 'family': fam, 'unit': 'A', 'seed': s, 'draw': dn,
                                            'k': d['k'], 'cols': d['cols'], 'base': mid, 'updates': ref['updates']}
            assert ref['cols'] == d['cols'] and ref['updates'] == 100 and ref['seed'] == s
Path('lx/fta').mkdir(parents=True, exist_ok=True)
jpath = Path('lx/fta/jobs.json')
if jpath.exists() and json.loads(jpath.read_text()) != jobs:
    raise SystemExit('lx/fta/jobs.json differs from this construction')
jpath.write_text(json.dumps(jobs, indent=1))
rules = {
    'question': 'Fine-tuned on the same k labelled validation blocks with the same recipe, how far do the step-2 '
                'off-target models stay from the target-site model A? Model A fine-tuned on these blocks is the fair '
                'reference for the step-2 results, because the blocks lie 512 px from the test band, much closer than '
                'the training region of A (1,792 px).',
    'models_seeds_draws': 'Longxi A models of DeepLab and SegFormer (main preregistration checkpoints), base seeds 17, 42, '
                          '123, 1, 2; the step-2 draws (k = 1 and 4: three draws each; k = 16: all blocks), identical '
                          'columns; 70 jobs.',
    'recipe': 'identical to the step-2 ft jobs: from the checkpoint, 100 updates, Adam 1e-4, batch 8, flips / quarter '
              'turns, BCE + Dice on valid pixels inside the drawn blocks, BatchNorm in train mode. fta_run.py is ft_run.py '
              'with only the job list and output directory changed (lx/fta); the diff is archived.',
    'thresholds': 'primary 0.5; secondary: chosen on the drawn blocks exactly as in step 2. Evaluation in the numerical '
                  'setting of lx_eval.py (TF32 off).',
    'comparisons': '(1) primary: A-ft at 0.5 vs the step-2 off-target ft at 0.5, paired by architecture, seed and draw, '
                   'per off-target cell (DeepLab B/C/D, SegFormer B/D) and k; d = IoU(A-ft) - IoU(u-ft). (2) the same at '
                   'the k-block threshold. Equivalence margin 0.05 IoU (the 5-point equivalence bound of the main '
                   'preregistration). Decision per cell and k over the PLANNED pairs (15 for k = 1 and 4, 5 for k = 16; '
                   'missing or diverged A-ft jobs count against every outcome): "A better" if median d >= 0.05 and >= 80 % '
                   'of planned pairs have d > 0; "off-target better" if median d <= -0.05 and >= 80 % have d < 0; '
                   '"small difference" if |median d| < 0.05 and >= 80 % have |d| < 0.05; otherwise "unclear".',
    'descriptive': 'A-ft minus A at 0.5 (same seed, stored main test histograms); A-ft minus A threshold-only on the same '
                   'blocks (same algorithm as step 2); A-ft minus scratch (step 2); AP of A-ft, of the off-target ft and '
                   'of A (formal_stats.ap_oracle on the stored histograms); predicted/true at 0.5.',
    'reading': 'k = 4 and 16 are read; k = 1 is reported only. If "small difference" holds at both k = 4 and k = 16 in at '
               'least 4 of 5 cells: write that after fine-tuning on four or more labelled blocks the training source '
               'matters little (within 5 IoU points of A fine-tuned on the same blocks). Else, if "A better" holds at k = '
               '4 in at least 4 of 5 cells: write that even after fine-tuning on the same blocks the target-site model '
               'stays ahead (report the median gap): a few labelled blocks repair the threshold and part of the ranking, '
               'not all of it. Otherwise no general statement; report per cell. All outcomes are reported.',
    'test_access': 'Third use of the Longxi test band (first: main preregistration, 12:28 UTC; second: step-2 addendum, '
                   '15:31 UTC). Every job opens it at most once (atomic marker written before the first test tile is '
                   'read; a job with a marker never runs again; markers without a result are reported).'}
scripts = ['fta_run.py', 'fta_prereg.py', 'fta_stats.py', 'fta_queue.sh', 'ft_run.py', 'lx_common.py', 'lx_train.py',
           'formal_common.py', 'formal_test_eval.py', 'formal_stats.py']
deps = ['lx/PREREGISTRATION.json', 'lx/split.csv', 'lx/fta/jobs.json', 'lx/test/ACCESS_LOG.json', 'lx/FT_PREREG.json',
        'lx/ft/FT_STATS.json', 'lx/ft/jobs.json'] + [f'lx/units/{u}.csv' for u in 'ABCD']
deps += sorted(str(p) for p in Path('lx/ft/runs').glob('*.json'))
deps += sorted(str(p) for p in Path('lx/ft/hist').glob('*.npz'))
deps += sorted(str(p) for p in Path('lx/valdry/hist').glob('*__orig.npz'))
deps += sorted(str(p) for p in Path('lx/test/hist').glob('*__orig.npz'))
deps += sorted(str(p) for p in (L.ROOT / 'src').rglob('*.py'))
deps += sorted(str(p) for p in (L.ROOT / 'configs/protocols/current').glob('*.json'))
pre = {'site': 'Longxi', 'addendum': 'target-site model fine-tuned on the same blocks (A control)',
       'status': 'draft' if args.draft else 'frozen', 'frozen_utc': datetime.now(timezone.utc).isoformat(),
       'main_prereg_sha256': L.sha('lx/PREREGISTRATION.json'), 'ft_prereg_sha256': L.sha('lx/FT_PREREG.json'),
       'ft_stats_sha256': L.sha('lx/ft/FT_STATS.json'), 'draws': draws, 'n_jobs': len(jobs),
       'base_models': list(base.values()), 'rules': rules,
       'script_sha256': {s: L.sha(s) for s in scripts}, 'dependency_sha256': {d: L.sha(d) for d in deps}}
if not args.draft:
    dry = Path('lx/fta/dry/runs')
    if not dry.exists() or len(list(dry.glob('*.json'))) < 2:
        raise SystemExit('run the validation dry run first')
    rename = {'test_iou@0.5': 'val_band_iou@0.5', 'test_iou@k_threshold': 'val_band_iou@k_threshold'}
    pre['dry_run_note'] = ('validation-band dry run (fta_run.py --dry-run, draft addendum); the drawn blocks lie inside the '
                           'evaluated band, so these IoU values only check the pipeline; the test band was not read')
    pre['dry_run_results'] = {p.stem: {rename.get(k, k): v for k, v in json.loads(p.read_text()).items()
                                       if k in ('test_iou@0.5', 'test_iou@k_threshold', 'minutes', 'diverged', 'n_train_tiles',
                                                'split')}
                              for p in dry.glob('*.json')}
out = Path('lx/FTA_PREREG_DRAFT.json' if args.draft else 'lx/FTA_PREREG.json')
out.write_text(json.dumps(pre, indent=1))
print(out, L.sha(out), len(jobs), 'jobs')
