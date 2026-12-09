"""Confirmatory test A (Longxi; fourth use of the test band): label location, the A control with far labels,
label-free TENT + source-prior quantile threshold, AdaBN after far fine-tuning. Writes lx/ca/jobs.json and
lx/CA_PREREG.json (frozen) or, with --draft, lx/CA_PREREG_DRAFT.json (for the validation dry run of ca_run.py).
Far draws: the three far draws of the validation-band pilot (lx/mp/draws.json, rand_pos_far_d0-d2), unchanged.
Near reference: the step-2 k = 4 fine-tuning results (lx/ft, second use of the test band), not re-run.
Chinese reading: ca_rules.md (hashed below).
usage: python ca_prereg.py --draft   |   python ca_prereg.py"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import lx_common as L
import mp_common as M
from formal_stats import Z0, ap_oracle, counts, iou, load

ap = argparse.ArgumentParser()
ap.add_argument('--draft', action='store_true')
args = ap.parse_args()
for p in ('lx/CA_PREREG.json', 'lx/ca/runs', 'lx/ca/opened', 'lx/ca/hist'):
    if Path(p).exists():
        raise SystemExit(f'{p} exists: the addendum is frozen or has run; refusing')
main = json.loads(Path('lx/PREREGISTRATION.json').read_text())
ft = json.loads(Path('lx/FT_PREREG.json').read_text())
fta = json.loads(Path('lx/FTA_PREREG.json').read_text())
assert ft['status'] == 'frozen' and fta['status'] == 'frozen'
ftst = json.loads(Path('lx/ft/FT_STATS.json').read_text())
assert not ftst['missing_jobs'] and not ftst['diverged_jobs'] and not ftst['opened_without_result'], 'step 2 incomplete'
ftast = json.loads(Path('lx/fta/FTA_STATS.json').read_text())
assert not ftast['missing_jobs'] and not ftast['diverged_jobs'], 'step 2b incomplete'
models = {m['id']: m for m in main['models']}
ftjobs = json.loads(Path('lx/ft/jobs.json').read_text())

# ---- geometry: the test band and the far draws of the pilot
test_rows = L.split_rows('test')
TEST_ROW0 = min(int(r['grid_row']) for r in test_rows)
assert TEST_ROW0 == 90, TEST_ROW0
TEST_TOP = TEST_ROW0 * M.STEP
val_rows = L.split_rows('val')
VAL_BOTTOM = max(int(r['grid_row']) for r in val_rows) * M.STEP + M.SIDE
mp = json.loads(Path('lx/mp/draws.json').read_text())['draws']
binfo = {tuple(b['block']): b for b in json.loads(Path('lx/mp/blocks.json').read_text())['blocks']}
draws = {}
for d in range(3):
    bl = mp[f'rand_pos_far_d{d}']
    dist = [int(TEST_TOP - (b[0] + 1) * M.BLOCK) for b in bl]
    assert min(dist) > 10000, (d, dist)
    draws[f'far_d{d}'] = {'pilot_draw': f'rand_pos_far_d{d}', 'blocks': bl, 'dist_to_test_px': dist,
                          'valid_px': [binfo[tuple(b)]['valid_px'] for b in bl],
                          'pos_frac': [round(binfo[tuple(b)]['pos_frac'], 4) for b in bl],
                          'labelled_pos_px': int(sum(binfo[tuple(b)]['valid_px'] * binfo[tuple(b)]['pos_frac'] for b in bl))}
# labelled pixels of the step-2 near draws (validation block columns), for the descriptive comparison
vids, vh = load('lx/valdry', main['models'][0]['id'], 'orig')
near = {}
for d in range(3):
    cols = ft['draws'][f'k4d{d}']['cols']
    sel = np.isin(vids[:, 2], cols)
    near[f'k4d{d}'] = {'cols': cols, 'dist_to_test_px': int(TEST_TOP - VAL_BOTTOM),
                       'labelled_px': int(vh[sel].sum()), 'labelled_pos_px': int(vh[sel][:, 1].sum())}

# ---- fixed references for the label-free rule (stored main test histograms; no new evaluation)
SEEDS = (17, 42, 123, 1, 2)
CELLS = (('DL', 'deeplab', 'B'), ('DL', 'deeplab', 'C'), ('DL', 'deeplab', 'D'), ('SF', 'segformer', 'B'),
         ('SF', 'segformer', 'D'))
expected = {(f, u) for f, us in main['collapsed_cells'].items() for u in us}
assert {(f'E2_{t}', u) for t, _, u in CELLS} == expected, 'cells must be the validation-selected collapsed cells'


def test_iou05(mid):
    _, h = load('lx/test', mid, 'orig')
    tp, fp, fn = counts(h, Z0)
    return float(iou(tp.sum(), fp.sum(), fn.sum()))


def test_ap(mid):
    return float(ap_oracle(load('lx/test', mid, 'orig')[1])[0])


refs = {'A_iou05': {}, 'base_iou05': {}, 'base_ap': {}}
for tag in ('DL', 'SF'):
    v = {s: test_iou05(f'LX_{tag}_A_s{s}') for s in SEEDS}
    refs['A_iou05'][tag] = {'per_seed': v, 'median': float(np.median(list(v.values())))}
for tag, _, u in CELLS:
    v = {s: test_iou05(f'LX_{tag}_{u}_s{s}') for s in SEEDS}
    a = {s: test_ap(f'LX_{tag}_{u}_s{s}') for s in SEEDS}
    med = float(np.median(list(v.values())))
    A = refs['A_iou05'][tag]['median']
    refs['base_iou05'][f'{tag}:{u}'] = {'per_seed': v, 'median': med, 'target': med + 0.5 * (A - med)}
    refs['base_ap'][f'{tag}:{u}'] = {'per_seed': a, 'median': float(np.median(list(a.values())))}


def entry(mid):
    e = {k: models[mid][k] for k in ('id', 'family', 'unit', 'seed', 'arch', 'checkpoint', 'checkpoint_sha256',
                                     'source_prior', 'val_threshold')}
    assert L.sha(e['checkpoint']) == e['checkpoint_sha256'], mid
    return e


jobs, base = {}, {}
for tag, arch, u in CELLS:
    for s in SEEDS:
        mid = f'LX_{tag}_{u}_s{s}'
        base[mid] = entry(mid)
        for d in range(3):
            nj = f'ft_{tag}_{u}_s{s}_k4d{d}'
            assert ftjobs[nj]['updates'] == 100 and ftjobs[nj]['seed'] == s
            jobs[f'far_{tag}_{u}_s{s}_far_d{d}'] = {'kind': 'farft', 'arch': arch, 'unit': u, 'seed': s, 'base': mid,
                                                    'draw': f'far_d{d}', 'blocks': draws[f'far_d{d}']['blocks'],
                                                    'updates': 100, 'adabn': tag == 'DL', 'near_job': nj}
        jobs[f'tentq_{tag}_{u}_s{s}'] = {'kind': 'tentq', 'arch': arch, 'unit': u, 'seed': s, 'base': mid, 'updates': 100}
for tag, arch in (('DL', 'deeplab'), ('SF', 'segformer')):
    for s in SEEDS:
        mid = f'LX_{tag}_A_s{s}'
        base[mid] = entry(mid)
        for d in range(3):
            jobs[f'Afar_{tag}_s{s}_far_d{d}'] = {'kind': 'Afar', 'arch': arch, 'unit': 'A', 'seed': s, 'base': mid,
                                                 'draw': f'far_d{d}', 'blocks': draws[f'far_d{d}']['blocks'],
                                                 'updates': 100}
Path('lx/ca').mkdir(parents=True, exist_ok=True)
jpath = Path('lx/ca/jobs.json')
if jpath.exists() and json.loads(jpath.read_text()) != jobs:
    raise SystemExit('lx/ca/jobs.json differs from this construction')
jpath.write_text(json.dumps(jobs, indent=1))
rules = {
    'question': 'Confirm on the test band two validation-band findings of the method pilots: (1) fine-tuning repairs '
                'the collapsed models only when the labelled blocks come from the deployment area (near), not from far '
                'parts of the same site; (2) label-free TENT on the deployment imagery plus a source-prior quantile '
                'threshold recovers part of the gap; plus the A control with far labels and AdaBN after far fine-tuning.',
    'setting': 'Longxi collapsed cells DeepLab B/C/D and SegFormer B/D; base seeds 17, 42, 123, 1, 2; k = 4. Far blocks: '
               'the three far draws of the validation-band pilot (rand_pos_far_d0-d2, unchanged; every block holds '
               '>= 1 % landslide pixels; all > 10,000 px from the test band, listed under draws). Near reference: the '
               'step-2 k = 4 fine-tuning (validation block columns, 512 px from the test band), not re-run, paired by '
               'seed and draw index d. Deployment imagery: the 308 test-band tiles, images only (transductive, as '
               'usual for test-time adaptation).',
    'recipe': 'fine-tuning as in step 2 and the pilots (mp_common.train_loop): from the checkpoint, 100 updates, Adam '
              '1e-4, batch 8, flips / quarter turns, BCE + Dice on valid pixels inside the blocks, BatchNorm in train '
              'mode. TENT: normalisation affine parameters only, entropy loss, 100 updates, batch 8, on the deployment '
              'imagery. Quantile threshold: the (1 - source_prior) quantile of the model logits over valid pixels of '
              'the deployment imagery. AdaBN (DeepLab only): BatchNorm statistics re-estimated (cumulative) on the '
              'deployment imagery after far fine-tuning. Evaluation: the lx_eval.py protocol of ft_run.py.',
    'rule_1_location': 'diff = IoU@0.5(near step-2 ft, k4d{d}) - IoU@0.5(far ft, far_d{d}), same cell and seed. "near '
                       'better" for a cell if the median diff >= 0.05. Reading: if >= 4 of 5 cells are "near better", '
                       'write that the labelled blocks must come from the deployment area (far labels of the same site '
                       'repair much less). Reported: share of positive pairs (of 15 planned), labelled positive pixels '
                       'of both draw sets.',
    'rule_2_A_control_far': 'd = IoU@0.5(A ft on the far blocks) - IoU@0.5(off-target ft on the same blocks), same arch, '
                            'seed, draw; margin 0.05; shares over the 15 planned pairs per cell (missing or diverged '
                            'jobs count against every outcome): "A better" if median d >= 0.05 and >= 80 % have d > 0; '
                            '"off-target better" if median d <= -0.05 and >= 80 % have d < 0; "small difference" if '
                            '|median d| < 0.05 and >= 80 % have |d| < 0.05; otherwise "unclear". Reading: >= 4 cells "A '
                            'better": with far labels the training source matters again; >= 4 cells "small difference": '
                            'the training source matters little even with far labels; otherwise per cell.',
    'rule_3_label_free': 'cell median (5 seeds) of IoU of the TENT-adapted model at its quantile threshold >= target = '
                         'base + 0.5 x (A - base), base and A = seed medians of IoU@0.5 on the stored main test '
                         'histograms (values under references). Reading: >= 3 of 5 cells reach the target: write that '
                         'TENT plus the quantile threshold recovers at least half the gap in most cells; otherwise not '
                         'confirmed. Reported: AP change, the base model at the quantile threshold without TENT.',
    'rule_4_adabn': 'DeepLab cells: improvement = IoU@0.5(far ft + AdaBN) - IoU@0.5(far ft), paired; "useful" if the cell '
                    'median >= 0.05; reading: >= 2 of 3 DeepLab cells useful.',
    'all': 'All outcomes are reported; missing or diverged jobs are not re-run and count as not meeting a rule.',
    'test_access': 'Fourth use of the Longxi test band (main preregistration 12-07 12:28 UTC; step-2 addendum 15:31 UTC; '
                   'step-2b addendum 19:09 UTC). Every job opens it at most once: an atomic marker is written before any '
                   'test-band tile (image or label) is read; a job with a marker never runs again; markers without a '
                   'result are reported. Nothing is chosen on the test band.'}
scripts = ['ca_run.py', 'ca_prereg.py', 'ca_stats.py', 'ca_queue.sh', 'ca_dry.sh', 'ca_rules.md', 'mp_common.py',
           'ft_run.py', 'lx_common.py', 'lx_train.py', 'formal_common.py', 'formal_test_eval.py', 'formal_stats.py']
deps = ['lx/PREREGISTRATION.json', 'lx/split.csv', 'lx/ca/jobs.json', 'lx/test/ACCESS_LOG.json', 'lx/FT_PREREG.json',
        'lx/FTA_PREREG.json', 'lx/ft/FT_STATS.json', 'lx/fta/FTA_STATS.json', 'lx/ft/jobs.json', 'lx/mp/draws.json',
        'lx/mp/blocks.json'] + [f'lx/units/{u}.csv' for u in 'ABCD']
deps += sorted(str(p) for p in Path('lx/ft/runs').glob('*.json'))
deps += sorted(str(p) for p in Path('lx/ft/hist').glob('*.npz'))
deps += sorted(str(p) for p in Path('lx/valdry/hist').glob('*__orig.npz'))
deps += sorted(str(p) for p in Path('lx/test/hist').glob('*__orig.npz'))
deps += sorted(str(p) for p in (L.ROOT / 'src').rglob('*.py'))
deps += sorted(str(p) for p in (L.ROOT / 'configs/protocols/current').glob('*.json'))
pre = {'site': 'Longxi', 'addendum': 'confirmatory test A (label location, A control far, TENT + quantile, AdaBN)',
       'status': 'draft' if args.draft else 'frozen', 'frozen_utc': datetime.now(timezone.utc).isoformat(),
       'main_prereg_sha256': L.sha('lx/PREREGISTRATION.json'), 'ft_prereg_sha256': L.sha('lx/FT_PREREG.json'),
       'fta_prereg_sha256': L.sha('lx/FTA_PREREG.json'), 'test_top_px': TEST_TOP, 'val_bottom_px': VAL_BOTTOM,
       'draws': draws, 'near_reference_draws': near, 'references': refs, 'n_jobs': len(jobs),
       'n_jobs_by_kind': {k: sum(1 for j in jobs.values() if j['kind'] == k) for k in ('farft', 'Afar', 'tentq')},
       'base_models': list(base.values()), 'rules': rules,
       'script_sha256': {s: L.sha(s) for s in scripts}, 'dependency_sha256': {d: L.sha(d) for d in deps}}
if not args.draft:
    dry = Path('lx/ca/dry/runs')
    if not dry.exists() or len(list(dry.glob('*.json'))) < 3:
        raise SystemExit('run the validation dry run first')
    pre['dry_run_note'] = ('validation-band dry run (ca_run.py --dry-run, draft addendum): the deployment imagery and '
                           'the evaluation are the validation band; these values only check the pipeline against the '
                           'pilots; the test band was not read')
    pre['dry_run_results'] = {}
    for p in dry.glob('*.json'):
        r = json.loads(p.read_text())
        pre['dry_run_results'][p.stem] = {k: r.get(k) for k in ('split', 'minutes', 'diverged', 'n_train_tiles')}
        for part in ('after', 'after_adabn', 'base_eval'):
            if part in r:
                pre['dry_run_results'][p.stem]['val_' + part] = {k: r[part].get(k) for k in ('iou@0.5', 'iou@kthr', 'ap')}
out = Path('lx/CA_PREREG_DRAFT.json' if args.draft else 'lx/CA_PREREG.json')
out.write_text(json.dumps(pre, indent=1))
print(out, L.sha(out), len(jobs), 'jobs', pre['n_jobs_by_kind'])
print('far draws', {k: (v['dist_to_test_px'], v['labelled_pos_px']) for k, v in draws.items()})
print('near draws', {k: (v['dist_to_test_px'], v['labelled_pos_px'], v['labelled_px']) for k, v in near.items()})
print('targets', {k: (round(v['median'], 4), round(v['target'], 4)) for k, v in refs['base_iou05'].items()},
      'A', {k: round(v['median'], 4) for k, v in refs['A_iou05'].items()})
