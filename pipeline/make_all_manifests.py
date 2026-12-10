"""Step-1 manifests of ALL available off-target tiles (status ok, positives > 0) for C_all and D_all at both target
sites. Moxitaidi target: C = Jiuzhai_UAV_0.5m + Longxi_UAV, D = Mengdong + Hokkaido + Palu + Lombok + Longxi_SAT.
Longxi target: C = Jiuzhai_UAV_0.5m + Moxitaidi_UAV_0.6m, D = Hokkaido + Lombok + Mengdong + Palu + Moxitaidi_SAT.
Writes lx/manifests_all/{site}_{C,D}_all.csv."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path('/root/autodl-tmp/landslide_project')
FIELDS = ['source', 'filename', 'img_path', 'mask_path', 'img_sha256', 'mask_sha256', 'provisional_valid_pixels',
          'valid_positive_pixels', 'valid_positive_fraction']
audit = [r for r in csv.DictReader(open(ROOT / 'data/interim/audits/e2_cd_candidate_audit_v1/per_image.csv', encoding='utf-8-sig'))
         if r['status'] == 'ok' and float(r['valid_positive_fraction']) > 0]
inv = {}
for s in ('Moxitaidi_UAV_0.6m', 'Moxitaidi_SAT'):
    inv[s] = [r for r in csv.DictReader(open(f'lx/inventory_{s}.csv', encoding='utf-8'))
              if r['status'] == 'ok' and int(r['valid_positive_pixels']) > 0]


def rows_of(source):
    return inv[source] if source in inv else [r for r in audit if r['source'] == source]


SETS = {'Moxitaidi_C_all': ['Jiuzhai_UAV_0.5m', 'Longxi_UAV'],
        'Moxitaidi_D_all': ['Mengdong', 'Hokkaido', 'Palu', 'Lombok', 'Longxi_SAT'],
        'Longxi_C_all': ['Jiuzhai_UAV_0.5m', 'Moxitaidi_UAV_0.6m'],
        'Longxi_D_all': ['Hokkaido', 'Lombok', 'Mengdong', 'Palu', 'Moxitaidi_SAT']}
Path('lx/manifests_all').mkdir(parents=True, exist_ok=True)
for name, sources in SETS.items():
    rows = []
    for s in sources:
        rows += [{**{k: r.get(k, '') for k in FIELDS}, 'source': s} for r in rows_of(s)]
    with open(f'lx/manifests_all/{name}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    prev = sum(int(r['valid_positive_pixels']) for r in rows) / sum(int(r['provisional_valid_pixels']) for r in rows)
    print(name, len(rows), dict(Counter(r['source'] for r in rows)), 'prevalence %.4f' % prev)
