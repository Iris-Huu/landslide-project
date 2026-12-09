"""Freezes formal/PREREGISTRATION.json before the test is opened: every model with its checkpoint hash and the
thresholds/AdaBN buffers fixed on validation tiles and the unlabelled pool, the evaluation and statistics scripts'
hashes, the hypotheses and decision rules. Prints the file's SHA-256 (passed to formal_test_eval.py)."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pilot


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


import numpy as np

models = json.loads(Path('formal/models.json').read_text())
for m in models:
    pt = json.loads((Path('formal/pretest') / f"{m['id']}.json").read_text())
    m.update(val_threshold=pt['val_threshold'], quantile_logit=pt['quantile_logit'], loc_logit=pt['loc_logit'],
             val_iou_0_5=pt['val']['iou@0.5'], val_ap=pt['val']['ap'], val_pred_pos_0_5=pt['val']['pred_pos_frac@0.5'])
    if pt.get('adabn_buffers'):
        m.update(adabn_buffers=pt['adabn_buffers'], adabn_buffers_sha256=sha(pt['adabn_buffers']))
    qs = Path('formal/pretest_qsens') / f"{m['id']}.json"
    if qs.exists():
        q = json.loads(qs.read_text())
        m.update(quantile_logit_x0_5=q['quantile_logit_x0_5'], quantile_logit_x2=q['quantile_logit_x2'],
                 quantile_x1_recomputed_minus_fixed=q['x1_minus_preregistered'])
# target prevalence of the 71 validation tiles on the fused mosaic (labels only; for the known-prior diagnostic)
_h = np.load(f"formal/valdry/hist/{models[0]['id']}__orig.npz")['hist'].astype(np.int64)
PI_T = float(_h[:, 1, :].sum() / _h.sum())
scripts = ['formal_test_eval.py', 'formal_stats.py', 'formal_common.py', 'formal_pretest.py', 'formal_registry.py',
           'formal_qsens.py', 'x1_eval.py', 'pilot.py', 'pilot_blur.py', 'dino_x3.py', 'dino_formal.py',
           'make_random_split.py', 'make_source_manifests.py']
# the student's code, protocol configs, test manifest and the DINOv3 encoder snapshots that the evaluation depends on
import dino_x3 as X  # noqa: E402

deps = sorted(str(p) for p in (pilot.ROOT / 'src').rglob('*.py'))
deps += sorted(str(p) for p in (pilot.ROOT / 'configs/protocols/current').glob('*.json'))
deps.append(str(pilot.ROOT / 'experiments/deeplab_n237_target_test_xYpsv4Wh/target_manifest_verified.csv'))
deps.append(str(pilot.ROOT / 'experiments/deeplab_n237_target_test_xYpsv4Wh/all_spatial_block_counts.npz'))
for _v in ('sat493m', 'lvd1689m'):
    _snap = Path(X.ROOT / X.CFG['variants'][_v]['snapshot'])
    deps += [str(_snap)] if _snap.is_file() else sorted(str(p) for p in _snap.rglob('*') if p.is_file())
pre = {
    'title': 'IGARSS 2027 satellite-to-UAV landslide segmentation: one-shot test preregistration',
    'status': 'frozen', 'frozen_utc': datetime.now(timezone.utc).isoformat(),
    'declaration_prior_test_access': (
        "The student's 12 DeepLab and 12 SegFormer E2 models and his earlier DINO A-unit heads were evaluated on the "
        "test tiles at threshold 0.5 before this preregistration; those 0.5 results are descriptive only. All other "
        "quantities here (threshold rules, AdaBN, target degradation) and all supervisor-trained models (E2_DL 10 seeds, "
        "DINO formal heads, X5, X5b, X9, X1) have never been evaluated on the test tiles."),
    'validation_usage': ('The 71 validation tiles were used for X2-X9, E3, AdaBN, the threshold rules and the choice of '
                         'the 3 m degradation level; no further exploration on validation after this file is frozen.'),
    'data': {'split_manifest': str(pilot.SPLIT), 'split_manifest_sha256': sha(pilot.SPLIT), 'test_tiles': 149,
             'validation_tiles': 71, 'unlabelled_pool': 'frozen A484 Moxitaidi UAV training images (labels never read)',
             'tile': 512, 'grid_step': 256, 'mosaic': "student's ProbabilityMosaic (equal mean, union validity, conflict check)",
             'block_side_px': 833, 'degradation': "student's degrade_to_gsd, nominal 0.6 m -> 3.0 m, labels/validity unchanged"},
    'threshold_rules': {
        '0.5': 'p >= 0.5',
        'val': 'per model, the 0.005-grid threshold maximising pooled IoU on the 71 validation tiles',
        'quantile': 'per model, the logit quantile on the unlabelled pool whose exceedance equals the source training prevalence',
        'loc': "per model, SCALAR Appendix C Logit-Otsu on the unlabelled pool",
        'note': 'thresholds act on the fused mosaic probability through 0.01-wide logit bins (bin edge at the threshold bin)'},
    'statistics': {
        'iou': 'pixel-pooled over all covered valid mosaic pixels; unit value = mean over seeds',
        'contrasts': 'B-A, D-C, C-A, D-B; D-cell deficit = D-(B+C-A); logit-scale deficit as sensitivity',
        'interval': 'block-bootstrap variance (10000 draws, seed 20261127, shared blocks) + sum c_u^2 s_u^2/n_u; t, df=min(n_u)-1',
        'recovery': 'R = 1 - |deficit_rule|/|deficit_0.5|; joint block (2000 draws, seed 20261128) x seed bootstrap (seed 20261129); '
                    'report delta per unit; overcorrection = sign flip with larger magnitude; not a recovery if D own change < half of the deficit change',
        'equivalence_margin': 0.05},
    'hypotheses': {
        'H1': ('Primary and only confirmatory test. Included backbones: those whose test 0.5 D-cell deficit is negative among '
               'DeepLab (E2_DL, 10 seeds), SegFormer (E2_SF, 3 seeds) and DINO (satellite-pretrained heads, 3 seeds). '
               'With the validation-chosen thresholds, every included backbone has R >= 0.5 and joint-bootstrap lower bound >= 0.5.'),
        'decision_order': ['not_applicable (no included backbone)', 'ranking_loss_dominates (min R < 0.2, or overcorrection, or D share < 0.5)',
                           'threshold_and_ranking_both (0.2 <= min R < 0.5)', 'confirmed (all lower bounds >= 0.5)',
                           'threshold_main_source_uncertain (otherwise)'],
        'title_rule': "confirmed -> 'Ranking Survives, Thresholds Do Not: ...'; otherwise -> 'Platform or Place? ...'",
        'secondary': ['quantile and LOC recovery', 'AdaBN: D AP up in every seed and other units mean AP change <= +0.01',
                      'target degradation 3 m: D AP up in every seed and oracle IoU +3 pp', 'X5 collapse/AP drop',
                      'X9 under-prediction (ratio < 0.5 in all seeds)', 'X5b blur augmentation (descriptive)',
                      'single-effect wording (four cases)', 'cross-backbone sign rule', 'DINO-lvd and student DeepLab as sensitivity']},
    'sensitivity_and_diagnostics': {
        'block_size': 'D-cell deficit (0.5 and validation-chosen thresholds) with 600- and 1250-px blocks; same pixels, other partition',
        'influence': 'drop the 1, 2 and 3 blocks with the most positive pixels; deficit, interval and R (val) recomputed',
        'quantile_prevalence': 'quantile rule at x0.5 and x2 of the source prevalence (pool only, formal_qsens.py)',
        'known_prior': 'logit threshold logit(pi_s) - logit(pi_t), pi_t = validation mosaic prevalence; diagnostic only',
        'temperature': 'T fitted per model on the validation histograms; test ECE before/after; cannot change a 0.5 decision',
        'role': 'none of these enters the H1 decision; they are reported as robustness checks'},
    'diagnostics': {'target_prevalence_val_mosaic': PI_T},
    'changes_after_first_validation_dry_run': [
        'first draft (sha256 731b120c738c88f302633de78a529fbbaf08ab788e6dcf19da9396891e1e073d) was used only for a dry run on the 71 validation tiles',
        "AdaBN secondary rule: 'other units mean AP not up' given a +0.01 tolerance (strict 0 decided on +0.002 changes)",
        'added the sensitivity analyses promised in plan v3 but missing from the first draft: block sides 600/1250, '
        'influence of the top 1-3 positive blocks, quantile x0.5/x2; added known-prior and temperature diagnostics; '
        'X1_random models summarised on the evaluated region (descriptive)',
        'after an independent code review: aborted evaluation attempts are archived, never overwritten; the statistics '
        'refuse histograms whose access log is incomplete or belongs to another preregistration; the student code, '
        'protocol configs, test manifest and DINOv3 snapshots are hash-frozen (dependency_sha256); the D share is '
        'defined for either sign of the 0.5 deficit (H1 decisions unaffected); one wording label renamed',
        'H1, its inclusion rule, thresholds, decision order and all models are unchanged'],
    'script_sha256': {s: sha(s) for s in scripts},
    'dependency_sha256': {d: sha(d) for d in deps},
    'models': models,
}
p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('formal/PREREGISTRATION.json')
if p.exists():
    raise SystemExit(f'{p} already exists; it is frozen')
p.write_text(json.dumps(pre, indent=1))
print('PREREGISTRATION', len(models), 'models; sha256', sha(p))
