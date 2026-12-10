"""Confirmatory test B (Moxitaidi; second use of its 149 test tiles): replicate at the second site the Longxi
few-label results on the collapsed cells DeepLab D and SegFormer D: (1) fine-tuning on 4 labelled near blocks versus
re-choosing only the threshold on them (Longxi step 2); (2) model A fine-tuned on the same near blocks (step 2b);
(3) near versus far labelled blocks (Longxi test A, rule 1). Near blocks: 833-px blocks of the 71 validation tiles
(512 px above the test tiles); far blocks: training-region blocks more than 10,000 px from the test tiles, each with
landslide pixels. Writes formal/cb/rows.json, formal/cb/blocks.json, formal/cb/jobs.json and formal/CB_PREREG.json
(frozen) or formal/CB_PREREG_DRAFT.json (--draft). Chinese reading: cb_rules.md.
usage: python cb_prereg.py --draft   |   python cb_prereg.py"""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import lx_common as L
import mp_common as M
import pilot

ap = argparse.ArgumentParser()
ap.add_argument('--draft', action='store_true')
args = ap.parse_args()
for p in ('formal/CB_PREREG.json', 'formal/cb/runs', 'formal/cb/opened', 'formal/cb/hist'):
    if Path(p).exists():
        raise SystemExit(f'{p} exists: the addendum is frozen or has run; refusing')
main = json.loads(Path('formal/PREREGISTRATION.json').read_text())
assert main['status'] == 'frozen'
tlog = json.loads(Path('formal/test/ACCESS_LOG.json').read_text())
vlog = json.loads(Path('formal/valdry3/ACCESS_LOG.json').read_text())
assert tlog['status'] == 'completed' and tlog['split'] == 'test' and vlog['status'] == 'completed' and vlog['split'] == 'val'
hashes = {t['filename']: (t['img_sha256'], t['mask_sha256']) for t in tlog['tiles'] + vlog['tiles']}
rows = {'train': [], 'val': [], 'test': []}
for r in csv.DictReader(pilot.SPLIT.open(encoding='utf-8-sig')):
    s = r['split_v1']
    if s not in rows:
        continue
    assert r['component'] == '2', r['filename']
    fn = r['filename']
    d = {'filename': fn, 'grid_row': int(r['grid_row']), 'grid_col': int(r['grid_col']),
         'img_path': str(pilot.UAV_DIR / 'img' / fn), 'mask_path': str(pilot.UAV_DIR / 'mask' / fn)}
    if s in ('val', 'test'):
        d['img_sha256'], d['mask_sha256'] = hashes[fn]
    else:  # training tiles: hashed here (the student's read_tile verifies every tile it reads)
        d['img_sha256'], d['mask_sha256'] = L.sha(d['img_path']), L.sha(d['mask_path'])
    rows[s].append(d)
assert (len(rows['train']), len(rows['val']), len(rows['test'])) == (484, 71, 149)
B, S, ST = M.BLOCK, M.SIDE, M.STEP
TEST_TOP = min(r['grid_row'] for r in rows['test']) * ST
VAL_BOTTOM = max(r['grid_row'] for r in rows['val']) * ST + S
TRAIN_BOTTOM = max(r['grid_row'] for r in rows['train']) * ST + S
assert VAL_BOTTOM <= TEST_TOP and TRAIN_BOTTOM <= min(r['grid_row'] for r in rows['val']) * ST


def block_stats(rs):
    cov, pos = {}, {}
    for r in rs:
        image, label, valid = L.read_tile(r, L.ROOT, S)
        valid = np.asarray(valid, bool)
        lab = np.asarray(label) > 0
        y0, x0 = r['grid_row'] * ST, r['grid_col'] * ST
        for by, bx in M.tile_blocks(r):
            ty0, ty1 = max(by * B - y0, 0), min((by + 1) * B - y0, S)
            tx0, tx1 = max(bx * B - x0, 0), min((bx + 1) * B - x0, S)
            if ty1 <= ty0 or tx1 <= tx0:
                continue
            key = (by, bx)
            if key not in cov:
                cov[key] = np.zeros((B, B), bool); pos[key] = np.zeros((B, B), bool)
            sy, sx = y0 + ty0 - by * B, x0 + tx0 - bx * B
            cov[key][sy:sy + ty1 - ty0, sx:sx + tx1 - tx0] |= valid[ty0:ty1, tx0:tx1]
            pos[key][sy:sy + ty1 - ty0, sx:sx + tx1 - tx0] |= (lab & valid)[ty0:ty1, tx0:tx1]
    out = {}
    for key in cov:
        v, p = int(cov[key].sum()), int(pos[key].sum())
        out[key] = {'block': list(key), 'valid_px': v, 'valid_frac': v / (B * B), 'pos_px': p, 'pos_frac': p / max(v, 1),
                    'dist_to_test_px': int(TEST_TOP - (key[0] + 1) * B)}
    return out


tb, vb = block_stats(rows['train']), block_stats(rows['val'])
near = sorted(k for k, b in vb.items() if b['valid_frac'] >= 0.5)
far = sorted(k for k, b in tb.items() if b['valid_frac'] >= 0.5 and b['pos_frac'] >= 0.01 and b['dist_to_test_px'] > 10000)
assert all(vb[k]['dist_to_test_px'] >= 0 for k in near), 'a near block reaches the test tiles'
print('near candidates', len(near), [(k, round(vb[k]['valid_frac'], 2), round(vb[k]['pos_frac'], 3)) for k in near])
print('far candidates', len(far), 'eligible train blocks', sum(b['valid_frac'] >= 0.5 for b in tb.values()))
assert len(near) >= 6 and len(far) >= 8, 'too few candidate blocks'
rng = np.random.default_rng(20261209)
draws = {}
for d in range(3):
    while True:  # Longxi step-2 rule: redraw when none of the k blocks holds landslide pixels
        sel = rng.choice(len(near), 4, replace=False)
        if any(vb[near[i]]['pos_px'] > 0 for i in sel):
            break
    bl = [list(near[i]) for i in sel]
    draws[f'near_d{d}'] = {'region': 'val', 'blocks': bl, 'dist_to_test_px': [vb[tuple(b)]['dist_to_test_px'] for b in bl],
                           'labelled_px': int(sum(vb[tuple(b)]['valid_px'] for b in bl)),
                           'labelled_pos_px': int(sum(vb[tuple(b)]['pos_px'] for b in bl))}
for d in range(3):
    sel = rng.choice(len(far), 4, replace=False)
    bl = [list(far[i]) for i in sel]
    draws[f'far_d{d}'] = {'region': 'train', 'blocks': bl, 'dist_to_test_px': [tb[tuple(b)]['dist_to_test_px'] for b in bl],
                          'labelled_px': int(sum(tb[tuple(b)]['valid_px'] for b in bl)),
                          'labelled_pos_px': int(sum(tb[tuple(b)]['pos_px'] for b in bl))}
models = {m['id']: m for m in main['models']}


def entry(mid):
    e = {k: models[mid][k] for k in ('id', 'family', 'unit', 'seed', 'arch', 'checkpoint', 'checkpoint_sha256',
                                     'source_prior', 'val_threshold')}
    assert L.sha(e['checkpoint']) == e['checkpoint_sha256'], mid
    return e


SEEDS = {'DL': (17, 42, 123, 1, 2), 'SF': (17, 42, 123)}
CELLS = (('DL', 'deeplab', 'E2_DL'), ('SF', 'segformer', 'E2_SF'))
prev = main['diagnostics']['target_prevalence_val_mosaic']
collapsed = {fam: float(np.mean([m['val_pred_pos_0_5'] / prev for m in main['models'] if m['family'] == fam
                                 and m['unit'] == 'D'])) for _, _, fam in CELLS}
assert all(v < 0.3 for v in collapsed.values()), collapsed
jobs, base = {}, {}
for tag, arch, fam in CELLS:
    for s in SEEDS[tag]:
        mid, mida = f'{fam}_D_s{s}', f'{fam}_A_s{s}'
        base[mid], base[mida] = entry(mid), entry(mida)
        for d in range(3):
            for kind, dn, b_id, u in (('near', f'near_d{d}', mid, 'D'), ('far', f'far_d{d}', mid, 'D'),
                                      ('Anear', f'near_d{d}', mida, 'A')):
                jid = f'{kind}_{tag}_s{s}_d{d}' if kind == 'Anear' else f'{kind}_{tag}_D_s{s}_d{d}'
                jobs[jid] = {'kind': kind, 'arch': arch, 'family': fam, 'unit': u, 'seed': s, 'base': b_id, 'draw': dn,
                             'region': draws[dn]['region'], 'blocks': draws[dn]['blocks'], 'updates': 100}
Path('formal/cb').mkdir(parents=True, exist_ok=True)
for name, obj in (('rows.json', rows), ('jobs.json', jobs),
                  ('blocks.json', {'train': [tb[k] for k in sorted(tb)], 'val': [vb[k] for k in sorted(vb)],
                                   'near_candidates': [list(k) for k in near], 'far_candidates': [list(k) for k in far]})):
    p = Path('formal/cb') / name
    if p.exists() and json.loads(p.read_text()) != json.loads(json.dumps(obj)):
        raise SystemExit(f'{p} differs from this construction')
    p.write_text(json.dumps(obj, indent=1))
rules = {
    'question': 'Do the Longxi few-label results replicate at Moxitaidi on its collapsed cells (DeepLab D, SegFormer D)? '
                '(1) fine-tuning on 4 near blocks beats re-choosing only the threshold on them; (2) the target-site '
                'model A fine-tuned on the same blocks is within 5 points; (3) near blocks beat far blocks.',
    'setting': 'Moxitaidi component 2; collapsed cells = unit D of E2_DL (seeds 17, 42, 123, 1, 2) and E2_SF (seeds 17, '
               '42, 123; only three exist), validation predicted/true cell means ' + json.dumps(collapsed) + '. Near '
               'blocks: global 833-px blocks with >= 50 % unique valid coverage by the 71 validation tiles (the '
               'validation region lies 512 px above the test tiles); 3 draws of 4, redrawn when none holds landslide '
               'pixels (Longxi step-2 rule). Far blocks: training-region (A484) blocks with >= 50 % coverage, >= 1 % '
               'landslide pixels and > 10,000 px vertical distance to the test tiles (Longxi test-A rule); 3 draws of '
               '4. Generator seed 20261209.',
    'recipe': 'as Longxi step 2 (mp_common.train_loop): from the checkpoint, 100 updates, Adam 1e-4, batch 8, flips / '
              'quarter turns, BCE + Dice on valid pixels inside the drawn blocks, BatchNorm in train mode. Evaluation: '
              'the 149 test tiles, fused mosaic and global 833-px blocks (the protocol of the main preregistration, '
              'ft_run.fused_block_hist), tile hashes of the main test access log checked.',
    'threshold_only': 'the base model with the threshold chosen on its stored validation histogram '
                      '(formal/valdry3/hist/<id>__orig.npz) restricted to the drawn blocks (0.005 probability grid, '
                      'pooled IoU, first maximum), applied to its stored test histogram (formal/test/hist); no new '
                      'evaluation.',
    'rule_1': 'diff = IoU@0.5(near ft) - IoU(threshold-only, same blocks), pairs = seed x draw; "fine-tuning better" if '
              'the median diff > 0 and >= 80 % of the planned pairs (DeepLab 15, SegFormer 9) are positive. Replicated '
              'if both cells.',
    'rule_2': 'd = IoU@0.5(A near ft) - IoU@0.5(near ft), same arch, seed, draw; margin 0.05; shares over planned pairs: '
              '"A better" if median d >= 0.05 and >= 80 % d > 0; "off-target better" if median d <= -0.05 and >= 80 % '
              'd < 0; "small difference" if |median d| < 0.05 and >= 80 % |d| < 0.05; otherwise "unclear". Replicated '
              '(training source matters little after fine-tuning on near blocks) if both cells "small difference".',
    'rule_3': 'diff = IoU@0.5(near ft) - IoU@0.5(far ft), same cell, seed, draw index; "near better" if the median diff '
              '>= 0.05. Replicated if both cells.',
    'all': 'All outcomes are reported; one cell meeting a rule is reported as partial replication. Missing or diverged '
           'jobs are not re-run and count as not meeting a rule.',
    'test_access': 'Second use of the Moxitaidi test tiles (main preregistration, 2026-12-07 05:15 UTC). Every job '
                   'opens them at most once: an atomic marker is written before any test tile is read; a job with a '
                   'marker never runs again; markers without a result are reported. Nothing is chosen on the test tiles.'}
scripts = ['cb_run.py', 'cb_prereg.py', 'cb_stats.py', 'cb_queue.sh', 'cb_dry.sh', 'cb_rules.md', 'mp_common.py',
           'ft_run.py', 'lx_common.py', 'lx_train.py', 'pilot.py', 'formal_common.py', 'formal_test_eval.py',
           'formal_stats.py']
deps = ['formal/PREREGISTRATION.json', 'formal/test/ACCESS_LOG.json', 'formal/valdry3/ACCESS_LOG.json',
        'formal/cb/rows.json', 'formal/cb/jobs.json', 'formal/cb/blocks.json', str(pilot.SPLIT)]
deps += sorted(f'formal/valdry3/hist/{mid}__orig.npz' for mid in base)
deps += sorted(f'formal/test/hist/{mid}__orig.npz' for mid in base)
deps += sorted(str(p) for p in (L.ROOT / 'src').rglob('*.py'))
deps += sorted(str(p) for p in (L.ROOT / 'configs/protocols/current').glob('*.json'))
pre = {'site': 'Moxitaidi', 'addendum': 'confirmatory test B (replication of the Longxi few-label results)',
       'status': 'draft' if args.draft else 'frozen', 'frozen_utc': datetime.now(timezone.utc).isoformat(),
       'main_prereg_sha256': L.sha('formal/PREREGISTRATION.json'), 'test_top_px': TEST_TOP, 'val_bottom_px': VAL_BOTTOM,
       'train_bottom_px': TRAIN_BOTTOM, 'draws': draws, 'n_near_candidates': len(near), 'n_far_candidates': len(far),
       'collapsed_val_pred_true': collapsed, 'n_jobs': len(jobs),
       'n_jobs_by_kind': {k: sum(1 for j in jobs.values() if j['kind'] == k) for k in ('near', 'far', 'Anear')},
       'base_models': list(base.values()), 'rules': rules,
       'script_sha256': {s: L.sha(s) for s in scripts}, 'dependency_sha256': {d: L.sha(d) for d in deps}}
if not args.draft:
    dry = Path('formal/cb/dry/runs')
    if not dry.exists() or len(list(dry.glob('*.json'))) < 3:
        raise SystemExit('run the validation dry run first')
    pre['dry_run_note'] = ('validation dry run (cb_run.py --dry-run, draft addendum): evaluated on the 71 validation '
                           'tiles, which contain the near blocks, so these values only check the pipeline; the test '
                           'tiles were not read')
    pre['dry_run_results'] = {}
    for p in dry.glob('*.json'):
        r = json.loads(p.read_text())
        pre['dry_run_results'][p.stem] = {k: r.get(k) for k in ('split', 'minutes', 'diverged', 'n_train_tiles')}
        if 'after' in r:
            pre['dry_run_results'][p.stem]['val_after'] = {k: r['after'].get(k) for k in ('iou@0.5', 'ap')}
out = Path('formal/CB_PREREG_DRAFT.json' if args.draft else 'formal/CB_PREREG.json')
out.write_text(json.dumps(pre, indent=1))
print(out, L.sha(out), len(jobs), 'jobs', pre['n_jobs_by_kind'])
print('draws', {k: (v['blocks'], v['dist_to_test_px'], v['labelled_pos_px'], v['labelled_px']) for k, v in draws.items()})
