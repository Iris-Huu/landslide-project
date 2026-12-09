"""Method pilots round 2: job list lx/mp2/jobs.json (validation band only). Uses the round-1 far draws and the
eligible near-zone blocks (block rows >= 23, unique valid coverage >= 50 %, landslide content NOT used)."""
import json
from pathlib import Path

import numpy as np

OUT = Path('lx/mp2')
OUT.mkdir(parents=True, exist_ok=True)
if (OUT / 'jobs.json').exists():
    raise SystemExit('lx/mp2/jobs.json exists; refusing to rebuild')
draws = json.loads(Path('lx/mp/draws.json').read_text())['draws']
bl = json.loads(Path('lx/mp/blocks.json').read_text())
near_any = [b for b in bl['eligible'] if b[0] >= 23]
rng = np.random.default_rng(202612082)
near_draws = {f'rand_near_d{d}': [near_any[i] for i in rng.choice(len(near_any), 4, replace=False)] for d in range(3)}
CELLS = (('DL', 'deeplab', 'B'), ('DL', 'deeplab', 'C'), ('DL', 'deeplab', 'D'), ('SF', 'segformer', 'B'),
         ('SF', 'segformer', 'D'))
jobs = {}
for tag, arch, u in CELLS:
    for s in (17, 42, 123):
        mid = f'LX_{tag}_{u}_s{s}'
        base = {'arch': arch, 'unit': u, 'seed': s, 'base': mid}
        for d in range(3):
            far = draws[f'rand_pos_far_d{d}']
            jobs[f'fttent_{tag}_{u}_s{s}_far_d{d}'] = dict(base, kind='fttent', draw=f'rand_pos_far_d{d}', blocks=far)
            jobs[f'ftdectent_{tag}_{u}_s{s}_far_d{d}'] = dict(base, kind='ftdectent', draw=f'rand_pos_far_d{d}', blocks=far)
            if tag == 'DL':
                jobs[f'ftadabn_{tag}_{u}_s{s}_far_d{d}'] = dict(base, kind='ftadabn', draw=f'rand_pos_far_d{d}', blocks=far)
            jobs[f'randnear_{tag}_{u}_s{s}_d{d}'] = dict(base, kind='randnear', draw=f'rand_near_d{d}',
                                                         blocks=near_draws[f'rand_near_d{d}'])
        jobs[f'guidednear_{tag}_{u}_s{s}'] = dict(base, kind='guidednear', draw='guided_near', blocks=None,
                                                  candidates=near_any)
        jobs[f'tentq_{tag}_{u}_s{s}'] = dict(base, kind='tentq', draw=None, blocks=None)
(OUT / 'jobs.json').write_text(json.dumps(jobs, indent=1))
(OUT / 'near_draws.json').write_text(json.dumps({'near_candidates': near_any, 'draws': near_draws}, indent=1))
print('near candidates', len(near_any), 'jobs', len(jobs),
      {k: sum(1 for j in jobs.values() if j['kind'] == k) for k in
       ('fttent', 'ftdectent', 'ftadabn', 'randnear', 'guidednear', 'tentq')})
