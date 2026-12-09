"""Single-source manifests (237 tiles each) from the student's per-image audit, stratified by positive fraction
like the N237 design (strata (0,1%), [1,5%), [5,10%), [10,100%]; largest-remainder quotas; seed 17).
Writes CSVs to ./manifests/ only."""
import csv
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path('/root/autodl-tmp/landslide_project')
rows = list(csv.DictReader(open(ROOT / 'data/interim/audits/e2_cd_candidate_audit_v1/per_image.csv', encoding='utf-8-sig')))
EDGES = [(0.0, 0.01), (0.01, 0.05), (0.05, 0.10), (0.10, 1.01)]
out_dir = Path('manifests'); out_dir.mkdir(exist_ok=True)
by_source = defaultdict(list)
for r in rows:
    if r['status'] == 'ok' and float(r['valid_positive_fraction']) > 0:
        by_source[r['source']].append(r)
for source, pool in sorted(by_source.items()):
    strata = defaultdict(list)
    for r in pool:
        f = float(r['valid_positive_fraction'])
        k = next(i for i, (lo, hi) in enumerate(EDGES) if lo < f <= hi or (i == 0 and f > 0 and f <= hi))
        strata[k].append(r)
    n = 237
    raw = {k: n * len(v) / len(pool) for k, v in strata.items()}
    quota = {k: int(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - quota[k], reverse=True)[: n - sum(quota.values())]:
        quota[k] += 1
    rng = random.Random(17)
    chosen = []
    for k in sorted(strata):
        chosen += rng.sample(sorted(strata[k], key=lambda r: r['filename']), quota[k])
    fields = ['unit', 'source', 'filename', 'img_path', 'mask_path', 'img_sha256', 'mask_sha256',
              'provisional_valid_pixels', 'valid_positive_pixels', 'valid_positive_fraction']
    with open(out_dir / f'{source}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(chosen)
    prev = sum(int(r['valid_positive_pixels']) for r in chosen) / sum(int(r['provisional_valid_pixels']) for r in chosen)
    print(f'{source:18} pool={len(pool):5d} chosen={len(chosen)} prevalence={prev:.4f} quotas={dict(sorted(quota.items()))}')
