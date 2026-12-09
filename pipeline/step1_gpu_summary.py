"""Step-1 item 5 (validation band only): training length and data volume, DeepLab, seeds 17 / 42 / 123.
Reads lx/check/*.json and the original models (Longxi lx/runs, Moxitaidi formal/runs); writes lx/check_summary.json.
Reading fixed in step1_rules.md section 5: under-training or small-N artefact unlikely if the mean validation
predicted / true ratio stays below 0.3; otherwise the collapse depends on the training budget or data volume."""
import json
from pathlib import Path

import numpy as np

import lx_common as L

SEEDS = (17, 42, 123)


def val(path):
    d = json.loads(Path(path).read_text())
    e = d['val'] if 'val' in d else d['evals'][-1]
    return {'pred_over_true': e['pred_pos_frac@0.5'] / e['true_pos_frac'], 'iou@0.5': e['iou@0.5'], 'ap': e['ap'],
            'oracle_iou': e['oracle_iou'], 'n_tiles': d.get('n_tiles'), 'steps': d.get('steps'), 'sched': d.get('sched'),
            'final_loss': (d.get('loss_every_200') or d.get('loss_every_100') or [[None, None]])[-1][1]}


G = {
    'Longxi A (main)': ['lx/runs/DL_A_s%d.json'],
    'Longxi B (main)': ['lx/runs/DL_B_s%d.json'],
    'Longxi B 1600 poly': ['lx/check/DL_B_1600poly_s%d.json'],
    'Longxi B 3200 poly': ['lx/check/DL_B_3200poly_s%d.json'],
    'Longxi C (main)': ['lx/runs/DL_C_s%d.json'],
    'Longxi C_all 3200 poly': ['lx/check/DL_Longxi_Call_3200poly_s%d.json'],
    'Longxi D (main)': ['lx/runs/DL_D_s%d.json'],
    'Longxi D 1600 poly': ['lx/check/DL_D_1600poly_s%d.json'],
    'Longxi D 3200 poly': ['lx/check/DL_D_3200poly_s%d.json'],
    'Longxi D_all 3200 poly': ['lx/check/DL_Longxi_Dall_3200poly_s%d.json'],
    'Moxitaidi A (formal)': ['formal/runs/E2_DL_A_s%d.json'],
    'Moxitaidi C (formal)': ['formal/runs/E2_DL_C_s%d.json'],
    'Moxitaidi C_all 3200 poly': ['lx/check/DL_Moxitaidi_Call_3200poly_s%d.json'],
    'Moxitaidi D (formal)': ['formal/runs/E2_DL_D_s%d.json'],
    'Moxitaidi D_all 3200 poly': ['lx/check/DL_Moxitaidi_Dall_3200poly_s%d.json'],
}
out = {'rules_sha256': L.sha('step1_rules.md'), 'groups': {}}
for name, pats in G.items():
    recs = [val(pats[0] % s) for s in SEEDS]
    g = {'per_seed': recs, **{k + '_mean': float(np.mean([r[k] for r in recs]))
                              for k in ('pred_over_true', 'iou@0.5', 'ap', 'oracle_iou')},
         'n_tiles': recs[0]['n_tiles'], 'steps': recs[0]['steps'], 'sched': recs[0]['sched']}
    out['groups'][name] = g
    print('%-28s tiles %-5s steps %-5s %-6s pred/true %.2f [%s]  IoU@0.5 %.3f  AP %.3f  oracle IoU %.3f' % (
        name, g['n_tiles'], g['steps'], g['sched'], g['pred_over_true_mean'],
        ' '.join('%.2f' % r['pred_over_true'] for r in recs), g['iou@0.5_mean'], g['ap_mean'], g['oracle_iou_mean']),
        flush=True)
checked = [n for n in G if ('poly' in n)]
below = {n: out['groups'][n]['pred_over_true_mean'] < 0.3 for n in checked}
out['below_0.3'] = below
out['reading'] = ('under-training or small-N artefact unlikely' if all(below.values()) else
                  'collapse depends on training budget or data volume in: ' + ', '.join(n for n, b in below.items() if not b))
print('READING', out['reading'], flush=True)
Path('lx/check_summary.json').write_text(json.dumps(out, indent=1))
