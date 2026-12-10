"""Longxi replication: write the preregistration.
  python lx_prereg.py --draft                       -> lx/PREREG_DRAFT.json  (for the validation dry run of lx_eval)
  python lx_prereg.py --draft --val-eval lx/valdry  -> lx/PREREG_DRAFT2.json (smoke test of lx_stats, with pi_t)
  python lx_prereg.py --val-eval lx/valdry          -> lx/PREREGISTRATION.json (frozen; the test may then be opened once)
Records every model with its checkpoint hash and pre-test thresholds, the cells judged collapsed on validation, the hashes
of every script and dependency (student code, protocol configs, Longxi split / pool / units / inventories, the
co-location probe, DINOv3 SAT snapshot and, once the dry run exists, the validation histograms used by the label
budget), the validation-mosaic prevalence, checks on the training units, and the decision rules."""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import dino_x3 as X
import lx_common as L

ap = argparse.ArgumentParser()
ap.add_argument('--draft', action='store_true')
ap.add_argument('--val-eval', default='')
args = ap.parse_args()
if not args.draft and not args.val_eval:
    raise SystemExit('the frozen preregistration needs --val-eval (a completed validation dry run)')
if not args.draft and ((L.LX / 'TEST_OPENED.json').exists() or Path('lx/test/ACCESS_LOG.json').exists()):
    raise SystemExit('the Longxi test has been opened; nothing can be frozen any more')
_vlog, _draft = Path('lx/valdry/ACCESS_LOG.json'), Path('lx/PREREG_DRAFT.json')
if args.draft and not args.val_eval and _vlog.exists() and _draft.exists():
    _v = json.loads(_vlog.read_text())
    if _v.get('status') == 'completed' and _v.get('prereg_sha256') == L.sha(_draft):
        raise SystemExit('lx/PREREG_DRAFT.json has a completed validation dry run; it is not overwritten')
models = json.loads(Path('lx/models.json').read_text())
KEYS = ('val_threshold', 'quantile_logit', 'quantile_logit_x0_5', 'quantile_logit_x2', 'loc_logit', 'pool_pred_pos_at_0')
for m in models:
    p = json.loads((Path('lx/pretest') / f"{m['id']}.json").read_text())
    m.update({k: p[k] for k in KEYS})
    m['val_summary'] = {k: p['val'][k] for k in ('iou@0.5', 'ap', 'pred_pos_frac@0.5', 'true_pos_frac', 'oracle_iou')}
    if L.sha(m['checkpoint']) != m['checkpoint_sha256']:
        raise SystemExit('checkpoint changed: ' + m['id'])

# checks on the training units (composition, no target-site tile outside the training rows, B placement rule)
units = {u: L.rows_of(L.UNIT_CSV[u]) for u in 'ABCD'}
src = {u: dict(Counter(r['source'] for r in units[u])) for u in 'ABCD'}
assert src['A'] == {'Longxi_UAV': 237} and src['B'] == {'Longxi_SAT': 237}, src
assert src['C'] == {'Jiuzhai_UAV_0.5m': 119, 'Moxitaidi_UAV_0.6m': 118}, src['C']
assert src['D'] == {'Hokkaido': 48, 'Lombok': 47, 'Mengdong': 48, 'Palu': 47, 'Moxitaidi_SAT': 47}, src['D']
splitmap = {r['filename']: r for r in L.rows_of(L.SPLIT)}
assert all(splitmap[r['filename']]['split'] == 'train' for r in units['A'] + L.rows_of(L.POOL))
inv = {r['filename']: r for r in L.rows_of(L.LX / 'inventory_longxi_sat.csv')}
assert all(float(inv[r['filename']]['uav_row']) <= 79.0 for r in units['B'])
# disclosure: overlap of each B tile with the footprint of the UAV training-region tiles (64-px cells)
cov = np.zeros((104 * 4 + 8, 51 * 4 + 8), bool)
for r in splitmap.values():
    if r['split'] == 'train':
        y, x = int(r['grid_row']) * 4, int(r['grid_col']) * 4
        cov[y:y + 8, x:x + 8] = True
ov = []
for r in units['B']:
    y, x = int(round(float(inv[r['filename']]['uav_row']) * 4)), int(round(float(inv[r['filename']]['uav_col']) * 4))
    y0, x0 = max(0, y), max(0, x)
    ov.append(cov[y0:max(y0, y + 8), x0:max(x0, x + 8)].sum() / 64.0)
ov = np.array(ov)
b_overlap = {'zero': int((ov == 0).sum()), 'below_half': int((ov < 0.5).sum()), 'at_least_half': int((ov >= 0.5).sum()),
             'mean': float(ov.mean())}

# collapsed cells, judged on validation only (before the test)
COLLAPSE_VAL = 0.3
ratio_val, collapsed = {}, {}
for fam in sorted({m['family'] for m in models}):
    ratio_val[fam] = {}
    for u in 'ABCD':
        ms = [m for m in models if m['family'] == fam and m['unit'] == u]
        ratio_val[fam][u] = float(np.mean([m['val_summary']['pred_pos_frac@0.5'] / m['val_summary']['true_pos_frac'] for m in ms]))
    collapsed[fam] = [u for u in 'BCD' if ratio_val[fam][u] < COLLAPSE_VAL]

scripts = ['lx_common.py', 'lx_inventory.py', 'lx_split.py', 'lx_train.py', 'lx_train.sh', 'lx_retry.sh', 'lx_dino.py',
           'lx_registry.py', 'lx_pretest.py', 'lx_eval.py', 'lx_stats.py', 'lx_prereg.py', 'pilot.py', 'formal_common.py',
           'formal_test_eval.py', 'formal_stats.py', 'dino_x3.py', 'longxi_coloc_probe.py', 'longxi_probe_masked.py']
deps = sorted(str(p) for p in (L.ROOT / 'src').rglob('*.py'))
deps += sorted(str(p) for p in (L.ROOT / 'configs/protocols/current').glob('*.json'))
_snap = Path(X.ROOT / X.CFG['variants']['sat493m']['snapshot'])
deps += [str(_snap)] if _snap.is_file() else sorted(str(p) for p in _snap.rglob('*') if p.is_file())
deps += ['lx/split.csv', 'lx/pool.csv', 'lx/split_summary.json', 'longxi_probe/probe.json', 'longxi_probe/probe_masked.json']
deps += [f'lx/units/{u}.csv' for u in 'ABCD'] + sorted(str(p) for p in Path('lx').glob('inventory_*.csv'))
pi_t, draft_sha = None, None
if args.val_eval:
    alog = json.loads(Path(args.val_eval, 'ACCESS_LOG.json').read_text())
    draft = Path('lx/PREREG_DRAFT.json')
    draft_sha = L.sha(draft)
    if alog.get('status') != 'completed' or alog.get('split') != 'val' or alog.get('prereg_sha256') != draft_sha:
        raise SystemExit('the validation dry run is not a completed run of lx/PREREG_DRAFT.json')
    dj = json.loads(draft.read_text())
    stats_side = {'lx_stats.py', 'lx_prereg.py', 'formal_stats.py'}  # cannot change the validation histograms
    for s, digest in {**dj['script_sha256'], **dj['dependency_sha256']}.items():  # everything else the dry run used
        if s not in stats_side and L.sha(s) != digest:
            raise SystemExit(f'{s} changed after the validation dry run; repeat the dry run')
    vfiles = sorted(Path(args.val_eval, 'hist').glob('*__orig.npz'))
    if len(vfiles) != len(models):
        raise SystemExit('validation histograms incomplete')
    for p in vfiles:
        if alog['hist_sha256'][p.name.replace('__orig.npz', '')] != L.sha(p):
            raise SystemExit('validation histogram changed after the dry run: ' + p.name)
    deps += [str(p) for p in vfiles]
    h = np.load(vfiles[0])['hist'].astype(np.int64)
    pi_t = float(h[:, 1].sum() / h.sum())  # validation-mosaic positive fraction (known-prior diagnostic)
probe_masked = json.loads(Path('longxi_probe/probe_masked.json').read_text())
rules = {
    'design': 'Second co-located site (Longxi River, CAS Landslide). Target = Longxi UAV; A = Longxi UAV, B = Longxi SAT '
              '(4 registered components, different acquisition date, sparser labels), C = Jiuzhai_UAV_0.5m 119 (student C '
              'rows) + Moxitaidi_UAV 118, D = Hokkaido 48 / Lombok 47 / Mengdong 48 / Palu 47 (student D rows) + '
              'Moxitaidi_SAT 47; N = 237 each. Split by UAV grid rows: train 0-81, buffer 82-84, val 85-86 (90 tiles), '
              'buffer 87-89, test 90-103 (308 tiles); pool = 484 random train-region tiles. DeepLab 400 updates and '
              'SegFormer 200 updates with the student\'s settings (Adam 1e-4, batch 8, no scheduler, no AMP, BCE + Dice, '
              'flips / quarter turns; checked against the student\'s SegFormer run records), 10 seeds each; DINOv3 '
              'SAT-493M linear head as at Moxitaidi, 3 seeds. Two SegFormer jobs (A, seeds 2 and 3) failed with CUDA out of '
              'memory while another GPU script ran and were rerun unchanged (lx_retry.sh).',
    'analysis': 'Identical to the Moxitaidi preregistration (formal_stats.py): rules 0.5 / val / quantile / LOC (+ quantile '
                'x0.5, x2, known prior as diagnostics); contrasts B-A, D-C, C-A, D-B and the D-cell deficit with the '
                'composite interval (block bootstrap 10000 draws seed 20261127 + seed variance, t with df = min n - 1); R '
                'with the joint block x seed bootstrap; 833-px blocks (600 / 1250 px and dropping the 1-3 blocks with the '
                'most positive pixels as sensitivity).',
    'H1_decision_table': 'Backbones with a negative 0.5 deficit enter. ranking_loss_dominates if min R < 0.2 or any '
                         'overcorrection or D share < 0.5; threshold_and_ranking_both if min R < 0.5; confirmed if every '
                         'joint-bootstrap lower bound >= 0.5; otherwise threshold_main_source_uncertain.',
    'replication_criteria': 'Per backbone: (i) 0.5 D-cell deficit negative with the composite interval excluding 0; '
                            '(ii) LOC recovers less than the validation-chosen threshold (R_loc < R_val). Cross-backbone '
                            'main conclusion as at Moxitaidi: same sign and at least two intervals excluding 0.',
    'cell_recovery': 'Added after the Longxi validation results (validation showed that unit B, not only D, can collapse '
                     'at this site; the test was not opened). A cell u in {B, C, D} is collapsed if its mean validation '
                     'predicted / true positive fraction at 0.5 is below 0.3 (collapsed_cells). A collapsed cell is '
                     'eligible if its test gap to A at 0.5 is negative with the composite interval excluding 0; other '
                     'collapsed cells are reported as not applicable and not counted. For each eligible cell: '
                     'R(u - A) = 1 - |(u - A)_rule| / |(u - A)_0.5|, joint block x seed bootstrap; own-change share = '
                     'change of u / change of (u - A). Decision: R < 0.2, overcorrection or own-change share < 0.5 -> '
                     'ranking_loss_dominates; R < 0.5 -> threshold_and_ranking_both; lower bound >= 0.5 -> '
                     'threshold_main_source_confirmed; otherwise threshold_main_source_uncertain. Primary claim at Longxi '
                     '(primary_claim): holds if every eligible cell is at least threshold_and_ranking_both under the '
                     'validation-chosen threshold and, in every eligible cell not flagged val_threshold_below_loc_clamp, '
                     'LOC recovers less than val; does not hold otherwise; not applicable if no cell is eligible. '
                     'Limitations stated in advance: the val grid stops at p = 0.005 and LOC is clamped to p >= 0.02 '
                     '(SCALAR Appendix C). A cell is flagged val_threshold_below_loc_clamp if more than half of its seeds '
                     'have a validation-chosen threshold below 0.02 (there LOC cannot reach val by construction, so its LOC '
                     'condition is reported but not counted), and val_threshold_at_grid_floor if more than half sit at '
                     '0.005 (R_val may then be truncated). Test AP (threshold-free) is reported alongside. The D-cell '
                     'deficit analysis and the H1 table are reported as at Moxitaidi.',
    'alarm': 'ratio = pool predicted-positive fraction at logit 0 / source prevalence; alarm if < 0.5; collapsed if test '
             'predicted-positive fraction at 0.5 < 0.3 x test positive fraction; primary scope excludes unit A (its pool '
             'contains its own training tiles), with A reported as secondary; useful if precision >= 0.8 and recall >= 0.6, '
             'judged only when >= 5 models collapse; Spearman reported.',
    'label_budget': 'Validation blocks = the 833-px global blocks merged per block column (the 768-px validation band '
                    'straddles two block rows; 16 merged blocks of about 768 x 833 px). k = 1, 2, 4, 8 random merged blocks '
                    'and all 16; 500 draws per k, seed 20261207, the same draw for every model; a draw without any positive '
                    'pixel is redrawn (counted). Threshold = 0.005-grid probability maximising pooled IoU on the drawn '
                    'blocks (ties: lowest). R for the D-cell deficit (if negative at 0.5) and for every eligible collapsed '
                    'cell gap to A; report median and 10-90 % of R, P(R >= 0.5) and the all-blocks value; "all" selects on the '
                    'fused validation mosaic, the preregistered val rule on unfused tiles (both reported).',
    'declaration_prior_test_access': 'No model output on the Longxi test rows was computed before the freeze. Label '
        'statistics of all Longxi UAV tiles (test rows included) were computed for the tile inventory, and the per-row '
        'positive fractions were looked at when the test band was placed at the southern end (rows 90-103, prevalence '
        'close to the site mean). The co-location probe used the whole UAV component (images and masks, validation and '
        'test rows included) to estimate the SAT offsets; with rows >= 82 blanked, the offsets of components 1 and 5 are '
        'unchanged and component 10 moves by (2, 1) px at 1/8 resolution, i.e. 16 x 8 px at full resolution '
        '(probe_masked.json); component 19 lies in rows >= 83 and is not used by B.',
    'reporting': 'Longxi is reported as a separate preregistered replication; the Moxitaidi results are not re-analysed.'}
pre = {'site': 'Longxi', 'status': 'draft' if args.draft else 'frozen', 'frozen_utc': datetime.now(timezone.utc).isoformat(),
       'models': models, 'diagnostics': {'target_prevalence_val_mosaic': pi_t}, 'rules': rules,
       'collapsed_cells': collapsed, 'collapse_ratio_val': ratio_val, 'collapse_threshold_val': COLLAPSE_VAL,
       'unit_sources': src, 'B_overlap_with_uav_training_footprint': b_overlap, 'probe_masked': probe_masked,
       'draft_sha256': draft_sha,
       'script_sha256': {s: L.sha(s) for s in scripts}, 'dependency_sha256': {d: L.sha(d) for d in deps}}
if args.draft:
    out = Path('lx/PREREG_DRAFT2.json' if args.val_eval else 'lx/PREREG_DRAFT.json')
else:
    out = Path('lx/PREREGISTRATION.json')
    if out.exists():
        raise SystemExit('frozen preregistration exists; refusing to overwrite')
out.write_text(json.dumps(pre, indent=1))
print(out, L.sha(out), len(models), 'models', len(pre['dependency_sha256']), 'dependencies', 'pi_t', pi_t)
print('collapsed cells (validation):', json.dumps(collapsed), json.dumps({f: {u: round(v, 3) for u, v in d.items()} for f, d in ratio_val.items()}))
print('B overlap with the UAV training footprint:', json.dumps(b_overlap))
